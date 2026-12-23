"""Lossless batched SQLite writes in the installed ROS bag schema and metadata.

The native writer creates the schema/metadata template. Subsequent CDR blobs are
committed together, without a lossy asynchronous rosbag cache or per-message
SQLite transactions. Standard ROS SequentialReader remains the consumer.
"""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import copy
from pathlib import Path
import sqlite3
import time

import yaml


class BatchedBagWriter:
    def __init__(self,directory,topics=None,*,split_seconds=300,split_bytes=0):
        import rosbag2_py
        self.directory=Path(directory)
        seed=rosbag2_py.SequentialWriter()
        seed.open(rosbag2_py.StorageOptions(uri=str(self.directory),storage_id='sqlite3',max_cache_size=0),
                  rosbag2_py.ConverterOptions('cdr','cdr'))
        for name,typename in (topics or {}).items():
            seed.create_topic(rosbag2_py.TopicMetadata(name=name,type=typename,serialization_format='cdr'))
        seed.close();seed=None
        self.template=yaml.safe_load((self.directory/'metadata.yaml').read_text())
        info=self.template['rosbag2_bagfile_information']
        self.path=self.directory/info['relative_file_paths'][0]
        self.connection=sqlite3.connect(self.path,check_same_thread=False)
        # Large CDR/JPEG blobs on FUSE otherwise generate thousands of small
        # 4 KiB writes. The empty native template can safely be repaged once;
        # the ROS reader supports the standard SQLite 64 KiB page size.
        self.connection.execute('PRAGMA journal_mode=DELETE')
        self.connection.execute('PRAGMA page_size=65536')
        self.connection.execute('VACUUM')
        self.schema=[r[0] for r in self.connection.execute(
            "SELECT sql FROM sqlite_master WHERE type IN ('table','index') AND sql IS NOT NULL")]
        self.schema_rows=self.connection.execute('SELECT * FROM schema').fetchall()
        self.topic_rows=self.connection.execute('SELECT * FROM topics ORDER BY id').fetchall()
        self.topic_ids={r[1]:r[0] for r in self.topic_rows}
        self.topics={r[1]:dict(name=r[1],type=r[2],serialization_format=r[3],offered_qos_profiles=r[4]) for r in self.topic_rows}
        self.split_ns=int(split_seconds*1e9);self.split_bytes=split_bytes
        self.pending=[];self.pending_bytes=0;self.pending_since=None
        self.counts=Counter();self.files=[];self.first=None;self.last=None
        self.chunk_count=0;self.chunk_bytes=0;self.closed=False
        self.io_timing=dict(max_flush_ms=0.,max_chunk_finish_ms=0.,max_checkpoint_close_ms=0.,flush_count=0)
        self.finalizer=ThreadPoolExecutor(max_workers=1,thread_name_prefix='bag-checkpoint')
        self.finishing=[]
        self._configure()

    def _configure(self):
        # One writer owns each chunk; live monitoring uses the progress file.
        # EXCLUSIVE avoids per-transaction shared-memory/FUSE lock operations.
        self.connection.execute('PRAGMA locking_mode=EXCLUSIVE')
        self.connection.execute('PRAGMA journal_mode=WAL')
        self.connection.execute('PRAGMA synchronous=NORMAL')
        self.connection.execute('PRAGMA busy_timeout=250')
        self.connection.execute('PRAGMA wal_autocheckpoint=0')
        self.connection.execute('PRAGMA cache_size=-32768')

    def create_topic(self,metadata):
        topic=dict(name=metadata.name,type=metadata.type,serialization_format=metadata.serialization_format,
                   offered_qos_profiles=metadata.offered_qos_profiles)
        if metadata.name in self.topics:
            if self.topics[metadata.name]!=topic:raise ValueError('Topic type/QoS changed')
            return
        index=len(self.topic_rows)+1
        row=(index,metadata.name,metadata.type,metadata.serialization_format,metadata.offered_qos_profiles)
        with self.connection:self.connection.execute('INSERT INTO topics VALUES(?,?,?,?,?)',row)
        self.topic_rows.append(row);self.topic_ids[metadata.name]=index;self.topics[metadata.name]=topic

    def write(self,topic,payload,stamp):
        if self.closed:raise RuntimeError('Bag is closed')
        remaining=[]
        for future in self.finishing:
            if future.done():future.result()
            else:remaining.append(future)
        self.finishing=remaining
        if len(self.finishing)>2:raise RuntimeError('Bag checkpoint backlog; disk cannot keep up')
        if self.first is not None and ((self.split_ns and stamp-self.first>=self.split_ns) or
                (self.split_bytes and self.chunk_bytes+len(payload)>self.split_bytes)):
            self._finish_chunk();self._open_chunk();self._metadata()
        if self.first is None:self.first=stamp
        self.last=stamp if self.last is None else max(stamp,self.last)
        if self.pending_since is None:self.pending_since=time.monotonic()
        self.pending.append((self.topic_ids[topic],stamp,payload,topic))
        self.pending_bytes+=len(payload);self.chunk_bytes+=len(payload)
        if len(self.pending)>=512 or self.pending_bytes>=4*1024*1024:self.flush()
        else:self.flush_due()

    def flush_due(self):
        if self.pending_since is not None and time.monotonic()-self.pending_since>=.1:self.flush()

    def flush(self):
        if not self.pending:return
        started=time.monotonic()
        with self.connection:
            self.connection.executemany('INSERT INTO messages(topic_id,timestamp,data) VALUES(?,?,?)',
                                        ((i,t,p) for i,t,p,_ in self.pending))
        for _,_,_,topic in self.pending:self.counts[topic]+=1
        self.chunk_count+=len(self.pending)
        self.pending.clear();self.pending_bytes=0;self.pending_since=None
        self.io_timing['flush_count']+=1
        self.io_timing['max_flush_ms']=max(self.io_timing['max_flush_ms'],(time.monotonic()-started)*1000)

    def _finish_chunk(self):
        started=time.monotonic()
        self.flush()
        # A closed chunk can take seconds to checkpoint on FUSE. It has no
        # further writes, so give its connection exclusively to a finalizer
        # while intake moves to the next chunk. close() joins all finalizers.
        self.finishing.append(self.finalizer.submit(self._checkpoint_close,self.connection))
        self.connection=None
        self.files.append(dict(path=self.path.name,starting_time=dict(nanoseconds_since_epoch=self.first or 0),
            duration=dict(nanoseconds=0 if self.first is None else self.last-self.first),message_count=self.chunk_count))
        self.io_timing['max_chunk_finish_ms']=max(self.io_timing['max_chunk_finish_ms'],(time.monotonic()-started)*1000)

    def _checkpoint_close(self,connection):
        started=time.monotonic()
        try:
            result=connection.execute('PRAGMA wal_checkpoint(TRUNCATE)').fetchone()
            if result[0]:raise RuntimeError('Bag checkpoint did not complete')
        finally:connection.close()
        self.io_timing['max_checkpoint_close_ms']=max(self.io_timing['max_checkpoint_close_ms'],
            (time.monotonic()-started)*1000)

    def _open_chunk(self):
        self.path=self.directory/f'{self.directory.name}_{len(self.files)}.db3'
        self.connection=sqlite3.connect(self.path,check_same_thread=False)
        self.connection.execute('PRAGMA page_size=65536')
        self._configure()
        with self.connection:
            self.connection.execute('BEGIN')
            for sql in self.schema:self.connection.execute(sql)
            self.connection.executemany('INSERT INTO schema VALUES(?,?)',self.schema_rows)
            self.connection.executemany('INSERT INTO topics VALUES(?,?,?,?,?)',self.topic_rows)
        self.first=self.last=None;self.chunk_count=self.chunk_bytes=0

    def _metadata(self):
        data=copy.deepcopy(self.template);info=data['rosbag2_bagfile_information']
        nonempty=[f for f in self.files if f['message_count']]
        start=min((f['starting_time']['nanoseconds_since_epoch'] for f in nonempty),default=0)
        end=max((f['starting_time']['nanoseconds_since_epoch']+f['duration']['nanoseconds'] for f in nonempty),default=start)
        info.update(duration=dict(nanoseconds=end-start),starting_time=dict(nanoseconds_since_epoch=start),
            message_count=sum(self.counts.values()),files=self.files,
            relative_file_paths=[f['path'] for f in self.files],topics_with_message_count=[
                dict(topic_metadata=metadata,message_count=self.counts[name]) for name,metadata in self.topics.items()])
        path=self.directory/'metadata.yaml';temporary=path.with_suffix('.yaml.tmp')
        temporary.write_text(yaml.safe_dump(data,sort_keys=False));temporary.replace(path)

    def close(self):
        if self.closed:return
        try:
            self._finish_chunk()
            for future in self.finishing:future.result()
            self._metadata();self.closed=True
        finally:self.finalizer.shutdown(wait=True)
