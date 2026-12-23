"""Fixed pool-world camera footprint through the calibrated flat water surface."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import yaml

from export_dynamics_training import quaternion_matrix

ROOT=Path(__file__).resolve().parents[1]


def inside_convex(points,polygon):
    points=np.asarray(points);polygon=np.asarray(polygon)
    edge=np.roll(polygon,-1,axis=0)-polygon
    offset=points[...,None,:]-polygon
    cross=edge[:,0]*offset[...,1]-edge[:,1]*offset[...,0]
    return np.all(cross>=-1e-8,axis=-1)|np.all(cross<=1e-8,axis=-1)


def clip_halfplane(polygon,normal,offset):
    """Clip a world polygon against normal dot XY >= offset."""
    result=[]
    for a,b in zip(polygon,np.roll(polygon,-1,axis=0)):
        da,db=a@normal-offset,b@normal-offset
        if da>=0:result.append(a)
        if (da>=0)!=(db>=0):result.append(a+(b-a)*da/(da-db))
    return np.asarray(result)


class CameraRegion:
    def __init__(self,depth=.6,margin=.30,pixel_margin=40.,roi_pixels=None,
                 *,center_roi=False,bottom_inset=0.):
        import cv2
        if not .25<=depth<=.625 or not .20<=margin<=.70 or not 10<=pixel_margin<=160:
            raise ValueError('Invalid camera collection depth or visibility margin')
        config=ROOT/'ros2_ws/src'
        self.camera=yaml.safe_load((config/'perception/calibration/rgb_camera.yaml').read_text())
        self.extrinsics=yaml.safe_load((config/'state_estimation/config/state_fusion_extrinsics.yaml').read_text())
        ref=yaml.safe_load((config/'perception/config/refractive_apriltag_rgb.yaml').read_text())['refractive_apriltag_pose']['ros__parameters']
        pool=yaml.safe_load((config/'state_estimation/config/pool_world.yaml').read_text())['/**']['ros__parameters']
        self.surface=float(pool['water_surface_z_m']);self.depth=depth;self.margin=margin
        self.center_roi=bool(center_roi);self.bottom_inset=float(bottom_inset)
        if not np.isfinite(bottom_inset) or not 0<=bottom_inset<=.5:
            raise ValueError('Invalid bottom boundary inset')
        self.width,self.height=self.camera['image_width'],self.camera['image_height']
        self.k=np.array(self.camera['camera_matrix']['data']).reshape(3,3)
        self.dist=np.array(self.camera['distortion_coefficients']['data'])
        transform=self.extrinsics['T_world_camera']
        self.origin=np.array(transform['translation_xyz'])
        self.rotation=quaternion_matrix(np.array(transform['rotation_xyzw']))
        self.eta=ref['n_air']/ref['n_water']
        self.marker_length=float(ref['marker_length_m'])
        if not np.allclose(ref['water_plane_normal'],[0,0,1]) or 'water_plane_d' in ref:
            raise ValueError('Collection footprint requires the live horizontal water-surface model')
        if self.origin[2]<=self.surface:raise ValueError('Expected an overhead air camera')
        self.tag_radius=max(np.linalg.norm(np.array(v['translation_xyz'])[:2])+ref['marker_length_m']/np.sqrt(2)
                            for v in self.extrinsics['T_body_tag'].values())
        if margin<self.tag_radius+.05:raise ValueError('Margin must cover the complete tag board and tracking reserve')
        # Construct at the highest anticipated board plane; a deeper plane has
        # a larger footprint. Runtime still tests actual depth/tilt/corners.
        self.highest_tag_z=self.surface-depth+max(v['translation_xyz'][2]
            for v in self.extrinsics['T_body_tag'].values())+.12
        if self.highest_tag_z>=self.surface:raise ValueError('Board envelope must be underwater')
        if roi_pixels is None:
            roi_pixels=[[pixel_margin,pixel_margin],[self.width-1-pixel_margin,pixel_margin],
                        [self.width-1-pixel_margin,self.height-1-pixel_margin],
                        [pixel_margin,self.height-1-pixel_margin]]
        roi=np.asarray(roi_pixels,dtype=np.float32)
        if roi.ndim!=2 or roi.shape[1]!=2 or len(roi)<4 or not np.isfinite(roi).all():
            raise ValueError('ROI requires at least four image points')
        if np.any(roi<0) or np.any(roi[:,0]>=self.width) or np.any(roi[:,1]>=self.height):
            raise ValueError('ROI points must be inside calibrated image dimensions')
        hull=cv2.convexHull(roi).reshape(-1,2)
        if len(hull)!=len(roi):raise ValueError('ROI must be a convex ordered polygon without interior points')
        self.roi=hull.astype(float)
        perimeter=np.vstack([a+(b-a)*np.linspace(0,1,33)[:,None]
            for a,b in zip(self.roi,np.roll(self.roi,-1,axis=0))])
        self.center_plane_z=self.surface-depth+float(np.mean([
            v['translation_xyz'][2] for v in self.extrinsics['T_body_tag'].values()]))
        if self.center_roi:
            # The white pixel ROI defines the CENTER boundary. No tag radius,
            # tracking disc, outer guard tolerance or endpoint inset is applied.
            footprint=self.pixel_to_world(perimeter,self.center_plane_z)[:,:2]
            edge_index=int(np.argmax((self.roi+np.roll(self.roi,-1,axis=0))[:,1]))
            edge_pixels=np.array([self.roi[edge_index],self.roi[(edge_index+1)%len(self.roi)]])
            a,b=self.pixel_to_world(edge_pixels,self.center_plane_z)[:,:2]
            normal=np.array([-(b-a)[1],(b-a)[0]])
            normal/=np.linalg.norm(normal)
            if (footprint.mean(0)-a)@normal<0:normal=-normal
            if normal[1]<=.5:raise ValueError('Bottom image edge does not face world +Y; check camera orientation')
            self.bottom_normal=normal
            # Translate this line by +Y * bottom_inset, measured in meters;
            # this is not a pixel offset or a normal-distance approximation.
            self.bottom_offset=float(a@normal+normal[1]*self.bottom_inset)
            self.boundary_world=clip_halfplane(footprint,normal,self.bottom_offset)
            if len(self.boundary_world)<3:raise ValueError('Bottom inset removes the collection region')
            self.footprint=self.boundary_world
            self.guard_lower=self.boundary_world.min(0);self.guard_upper=self.boundary_world.max(0)
            center=(self.guard_lower+self.guard_upper)/2
            half=(self.guard_upper-self.guard_lower)/2
            def visible(scale):
                lo,hi=center-scale*half,center+scale*half
                corners=np.array([lo,[hi[0],lo[1]],hi,[lo[0],hi[1]]])
                boundary=np.vstack([a+(b-a)*np.linspace(0,1,65)[:,None]
                    for a,b in zip(corners,np.roll(corners,-1,axis=0))])
                return self.contains_many(boundary).all()
            lo,hi=0.,1.
            for _ in range(28):
                mid=(lo+hi)/2
                if visible(mid):lo=mid
                else:hi=mid
            # Only a sub-millimeter numerical reserve; no activity-area margin.
            self.lower=center-lo*half+1e-6;self.upper=center+lo*half-1e-6
            if min(self.upper-self.lower)<.20:raise ValueError('Usable center region is too narrow')
            return
        footprint=self.pixel_to_world(perimeter,self.highest_tag_z)[:,:2]
        self.footprint=footprint
        center=np.mean(footprint,axis=0);half=(footprint.max(0)-footprint.min(0))/2
        angles=np.linspace(0,2*np.pi,32,endpoint=False)
        disc=margin*np.c_[np.cos(angles),np.sin(angles)]
        # Largest homothetic world-X/Y rectangle whose expanded boundary is
        # visible. Projection includes distortion and Snell refraction.
        def visible(scale):
            lo,hi=center-scale*half,center+scale*half
            corners=np.array([lo,[hi[0],lo[1]],hi,[lo[0],hi[1]]])
            boundary=np.vstack([a+(b-a)*np.linspace(0,1,17)[:,None]
                for a,b in zip(corners,np.roll(corners,-1,axis=0))])
            expanded=(boundary[:,None,:]+disc).reshape(-1,2)
            xyz=np.c_[expanded,np.full(len(expanded),self.highest_tag_z)]
            return inside_convex(self.world_to_pixel(xyz),self.roi).all()
        lo,hi=0.,1.
        if not visible(0.):raise ValueError('ROI is too small for the robot and tracking margins')
        for _ in range(26):
            mid=(lo+hi)/2
            if visible(mid):lo=mid
            else:hi=mid
        # Additional numerical/polygon sampling reserve.
        self.lower=center-.98*lo*half;self.upper=center+.98*lo*half
        if min(self.upper-self.lower)<.20:raise ValueError('Usable camera region is too narrow')

    def pixel_to_world(self,pixels,z):
        import cv2
        p=cv2.undistortPointsIter(np.asarray(pixels,dtype=float).reshape(-1,1,2),self.k,self.dist,
            None,None,(cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,50,1e-12)).reshape(-1,2)
        ray=np.c_[p,np.ones(len(p))]@self.rotation.T
        ray/=np.linalg.norm(ray,axis=1)[:,None]
        if np.any(ray[:,2]>=-1e-6):raise ValueError('Camera ROI contains a ray above the water horizon')
        surface=self.origin+((self.surface-self.origin[2])/ray[:,2])[:,None]*ray
        water=self.eta*ray
        water[:,2]=-np.sqrt(1.-self.eta**2*(1.-ray[:,2]**2))
        return surface+((z-self.surface)/water[:,2])[:,None]*water

    def world_to_pixel(self,points):
        import cv2
        points=np.asarray(points,dtype=float).reshape(-1,3)
        if np.any(points[:,2]>=self.surface):raise ValueError('Expected submerged tag points')
        horizontal=points[:,:2]-self.origin[:2];radius=np.linalg.norm(horizontal,axis=1)
        air_height=self.origin[2]-self.surface;water_depth=self.surface-points[:,2]
        lo=np.zeros(len(points));hi=np.full(len(points),np.pi/2-1e-7)
        for _ in range(42):
            angle=(lo+hi)/2;water_sine=self.eta*np.sin(angle)
            distance=air_height*np.tan(angle)+water_depth*water_sine/np.sqrt(1-water_sine**2)
            short=distance<radius;lo=np.where(short,angle,lo);hi=np.where(short,hi,angle)
        angle=(lo+hi)/2
        unit=horizontal/np.maximum(radius[:,None],1e-15)
        air_world=np.c_[unit*np.sin(angle)[:,None],-np.cos(angle)]
        air_camera=air_world@self.rotation
        if np.any(air_camera[:,2]<=0):raise ValueError('Point is behind camera')
        return cv2.projectPoints(air_camera,np.zeros(3),np.zeros(3),self.k,self.dist)[0].reshape(-1,2)

    def contains(self,xy):
        xy=np.asarray(xy)
        if self.center_roi:return bool(self.contains_many(xy.reshape(1,2))[0])
        return bool(np.isfinite(xy).all() and np.all(xy>=self.lower) and np.all(xy<=self.upper))

    def contains_many(self,xy):
        xy=np.asarray(xy,dtype=float).reshape(-1,2)
        valid=np.isfinite(xy).all(axis=1)
        result=np.zeros(len(xy),dtype=bool)
        if valid.any():
            pts=np.c_[xy[valid],np.full(valid.sum(),self.center_plane_z)]
            result[valid]=(inside_convex(self.world_to_pixel(pts),self.roi)
                           & (xy[valid]@self.bottom_normal>=self.bottom_offset-1e-9))
        return result

    def tag_corners(self,xy,yaw=0.,body_z=None,roll=0.,pitch=0.):
        from math import cos,sin
        rz=np.array([[cos(yaw),-sin(yaw),0],[sin(yaw),cos(yaw),0],[0,0,1.]])
        ry=np.array([[cos(pitch),0,sin(pitch)],[0,1,0],[-sin(pitch),0,cos(pitch)]])
        rx=np.array([[1.,0,0],[0,cos(roll),-sin(roll)],[0,sin(roll),cos(roll)]])
        rr=rz@ry@rx
        size=self.marker_length/2
        corners=np.array([[-size,-size,0],[size,-size,0],[size,size,0],[-size,size,0]])
        values=[]
        for tag in self.extrinsics['T_body_tag'].values():
            rpy=np.deg2rad(tag['rotation_rpy_deg'])
            # Current platform's tag plane is horizontal; in-plane orientation
            # rotates the square but must still be included for corner checks.
            r,p,y=rpy
            rz_t=np.array([[cos(y),-sin(y),0],[sin(y),cos(y),0],[0,0,1.]])
            ry_t=np.array([[cos(p),0,sin(p)],[0,1,0],[-sin(p),0,cos(p)]])
            rx_t=np.array([[1.,0,0],[0,cos(r),-sin(r)],[0,sin(r),cos(r)]])
            body=corners@(rz_t@ry_t@rx_t).T+tag['translation_xyz']
            values.extend(body@rr.T+[*xy,self.surface-self.depth if body_z is None else body_z])
        return np.asarray(values)

    def describe(self):
        result=dict(frame='pool_world_ROS_XY; geometry_independent_of_vehicle_heading',
            target_depth_m=self.depth,world_lower_xy_m=self.lower.tolist(),world_upper_xy_m=self.upper.tolist(),
            roi_pixels=self.roi.tolist(),image_size=[self.width,self.height],
            board_and_tracking_margin_m=self.margin,highest_tag_plane_z_m=self.highest_tag_z,
            model='calibrated_distorted_camera_plus_flat_surface_Snell_refraction',
            limitation='geometry_does_not_guarantee_detection_under_ripples_occlusion_or_motion_blur')
        if self.center_roi:
            result.update(boundary_mode='center_roi',bottom_inset_world_y_m=self.bottom_inset,
                center_projection_plane_z_m=self.center_plane_z,
                center_boundary_world_xy_m=self.boundary_world.tolist(),
                center_boundary_pixels=self.world_to_pixel(np.c_[self.boundary_world,
                    np.full(len(self.boundary_world),self.center_plane_z)]).tolist(),
                board_and_tracking_margin_m=0.,tag_corner_boundary_enforced=False)
        return result
