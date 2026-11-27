"""Offline rig refinement from overlapping, partially visible known boards.

Requires new-session intrinsics and a connected camera graph. Produces fixed-
intrinsic camera/board transforms; never reads hardware or applies a calibration.
"""
from __future__ import annotations

import cv2
import numpy as np
import time
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation


def board_pose(observation, intrinsic, template):
    objects = observation.object_points_m if observation.object_points_m is not None else template
    objects = np.asarray(objects, dtype=np.float64).reshape(-1, 3)
    pixels = np.asarray(observation.corners_px, dtype=np.float64).reshape(-1, 2)
    if len(objects) < 4 or len(objects) != len(pixels) or not np.isfinite(pixels).all():
        return None
    if np.linalg.matrix_rank(objects - objects.mean(axis=0), tol=1e-7) < 2:
        return None
    ok, r, t = cv2.solvePnP(objects, pixels, intrinsic['K'], intrinsic['distortion'], flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return None
    rotation = cv2.Rodrigues(r)[0]
    if np.any((objects @ rotation.T + t.reshape(3))[:, 2] <= .001):
        return None
    transform = np.eye(4); transform[:3,:3] = rotation; transform[:3,3] = t.reshape(3)
    return transform


def prepare_board_poses(samples, camera_order, intrinsics, template):
    """One PnP per measured view, reused with the same fixed intrinsics."""
    return {(id(sample),camera):board_pose(obs,intrinsics[camera],template)
            for sample in samples for camera in camera_order
            if (obs:=sample.observations.get(camera)) and obs.found and obs.corners_px is not None}


def relative_from_board_views(samples, left_id, right_id, intrinsics, template, minimum, *, board_poses=None):
    """Known board coordinates allow different tag IDs in the same capture."""
    transforms = []
    for sample in samples:
        a, b = sample.observations.get(left_id), sample.observations.get(right_id)
        if not a or not b or not a.found or not b.found:
            continue
        left = board_poses.get((id(sample),left_id)) if board_poses is not None else board_pose(a,intrinsics[left_id],template)
        right = board_poses.get((id(sample),right_id)) if board_poses is not None else board_pose(b,intrinsics[right_id],template)
        if left is not None and right is not None:
            transforms.append(right @ np.linalg.inv(left))
    if len(transforms) < minimum:
        return None
    rotations = Rotation.from_matrix(np.array([t[:3,:3] for t in transforms]))
    rotation = rotations.mean().as_matrix()
    positions = np.array([t[:3,3] for t in transforms])
    center = np.median(positions,axis=0)
    distances = np.linalg.norm(positions-center,axis=1)
    angles = Rotation.from_matrix(np.array([t[:3,:3] @ rotation.T for t in transforms])).magnitude()
    keep = (distances <= max(.01, float(np.median(distances))*3)) & (angles <= max(np.deg2rad(3),float(np.median(angles))*3))
    # Input sufficiency (above) and robust initialization support are different.
    # All measured views still enter bundle adjustment and final residual gates.
    if int(keep.sum()) < max(3,(minimum+1)//2):
        return None
    result = np.eye(4)
    result[:3,:3] = rotations[keep].mean().as_matrix()
    result[:3,3] = np.median(positions[keep],axis=0)
    return result, int(keep.sum())


def refine_rig(samples, camera_order, intrinsics, transforms, template, max_nfev=60, *, board_poses=None, progress_callback=None):
    """Sparse robust bundle adjustment, fixed cam0 gauge and fixed lens values."""
    boards, measurements = [], []
    for sample in samples:
        usable=[]
        for camera in camera_order:
            obs=sample.observations.get(camera)
            if obs and obs.found and obs.corners_px is not None:
                pose=board_poses.get((id(sample),camera)) if board_poses is not None else board_pose(obs,intrinsics[camera],template)
                if pose is not None:usable.append((camera,obs,pose))
        if len(usable)<2:
            continue
        best=max(usable,key=lambda x:len(x[1].corners_px))
        board=np.linalg.inv(transforms[best[0]]) @ best[2]
        index=len(boards); boards.append(board)
        for camera,obs,_ in usable:
            objects=obs.object_points_m if obs.object_points_m is not None else template
            measurements.append((camera,index,np.asarray(objects,dtype=float).reshape(-1,3),np.asarray(obs.corners_px,dtype=float).reshape(-1,2)))
    if not boards:
        raise RuntimeError('no multi-camera board poses for joint refinement')
    offset=6*(len(camera_order)-1)
    camera_offsets={c:6*i for i,c in enumerate(camera_order[1:])}
    pack=lambda t:np.r_[Rotation.from_matrix(t[:3,:3]).as_rotvec(),t[:3,3]]
    x0=np.concatenate([pack(transforms[c]) for c in camera_order[1:]]+[pack(t) for t in boards])
    groups=[]; row_offset=0
    sparsity=lil_matrix((sum(2*len(m[2]) for m in measurements),len(x0)),dtype=int)
    for c in camera_order:
        entries=[m for m in measurements if m[0]==c]
        objects=np.concatenate([m[2] for m in entries]); pixels=np.concatenate([m[3] for m in entries])
        indices=np.concatenate([np.full(len(m[2]),m[1],dtype=int) for m in entries])
        for m in entries:
            rows=slice(row_offset,row_offset+2*len(m[2]))
            if c in camera_offsets:sparsity[rows,camera_offsets[c]:camera_offsets[c]+6]=1
            at=offset+6*m[1]; sparsity[rows,at:at+6]=1
            row_offset+=2*len(m[2])
        groups.append((c,objects,pixels,indices))

    residual_calls = 0
    last_progress = 0.
    def residual(x, depths=False):
        nonlocal residual_calls,last_progress
        residual_calls += 1
        now=time.monotonic()
        if progress_callback is not None and not depths and now-last_progress >= 1.:
            last_progress=now
            progress_callback({'stage':'joint_refinement_progress','residual_calls':residual_calls,
                               'message':'전체 최적화 평가 중 · 수치 미분 평가 포함'})
        b=x[offset:].reshape(-1,6)
        rotations=Rotation.from_rotvec(b[:,:3]).as_matrix()
        errors=[]; positive=True
        for c,objects,pixels,indices in groups:
            rig=np.einsum('nij,nj->ni',rotations[indices],objects)+b[indices,3:]
            if c in camera_offsets:
                pose=x[camera_offsets[c]:camera_offsets[c]+6]
                r,t=pose[:3],pose[3:]
            else:r,t=np.zeros(3),np.zeros(3)
            projected,_=cv2.projectPoints(rig,r,t,intrinsics[c]['K'],intrinsics[c]['distortion'])
            errors.append((projected.reshape(-1,2)-pixels).ravel())
            if depths:positive &= bool(np.all((rig @ Rotation.from_rotvec(r).as_matrix().T+t)[:,2]>.001))
        result=np.concatenate(errors)
        return (result,positive) if depths else result

    before=residual(x0)
    fit=least_squares(residual,x0,jac_sparsity=sparsity.tocsr(),method='trf',loss='soft_l1',f_scale=1.,
                      x_scale='jac',max_nfev=max_nfev,ftol=1e-5,xtol=1e-6,gtol=1e-5)
    after,positive=residual(fit.x,True)
    rms=lambda e:float(np.sqrt(np.mean(np.sum(e.reshape(-1,2)**2,axis=1))))
    accepted=bool(np.isfinite(fit.x).all() and positive and rms(after)<=rms(before)+1e-8)
    chosen=fit.x if accepted else x0
    result={camera_order[0]:np.eye(4)}
    for c in camera_order[1:]:
        p=chosen[camera_offsets[c]:camera_offsets[c]+6]
        t=np.eye(4);t[:3,:3]=Rotation.from_rotvec(p[:3]).as_matrix();t[:3,3]=p[3:];result[c]=t
    errors=residual(chosen)
    camera_rms={};camera_residuals={};start=0
    for c,obj,_,_ in groups:
        end=start+2*len(obj);camera_rms[c]=rms(errors[start:end])
        distances=np.linalg.norm(errors[start:end].reshape(-1,2),axis=1)
        camera_residuals[c]={'p50_px':float(np.percentile(distances,50)),
                             'p95_px':float(np.percentile(distances,95)),
                             'max_px':float(distances.max()),'points':len(distances)}
        start=end
    return result,{'method':'fixed_intrinsics_sparse_board_bundle','accepted':accepted,'converged':bool(fit.success),
                   'rms_before_px':rms(before),'rms_after_px':rms(errors),'camera_rms_px':camera_rms,
                   'board_views':len(boards),'observations':len(measurements),'nfev':int(fit.nfev),
                    'reference_camera':camera_order[0],'loss':'soft_l1',
                    'camera_residuals_px':camera_residuals,'residual_calls':residual_calls,
                    'positive_depth':bool(positive),'termination_status':int(fit.status),
                    'termination_message':str(fit.message),'optimality':float(fit.optimality)}
