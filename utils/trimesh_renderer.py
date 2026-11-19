import trimesh
import pyrender
import numpy as np
from PIL import Image, ImageEnhance


class trimesh_renderer():
    def __init__(self, img_w, img_h):
        self.img_w = img_w
        self.img_h = img_h
        self.default_focal = 500
        # Create ONE renderer/context and reuse it everywhere in this class
        self.renderer = pyrender.OffscreenRenderer(
            viewport_width=img_w,
            viewport_height=img_h,
            point_size=1.0
        )

    def close(self):
        """Explicitly release the OpenGL context when you're done with this object."""
        if getattr(self, "renderer", None) is not None:
            self.renderer.delete()
            self.renderer = None

    def __del__(self):
        # Best-effort cleanup; avoid raising during interpreter shutdown.
        try:
            self.close()
        except Exception:
            pass

    def __call__(self, fuze_trimesh, rot=None, t=None, image=None,
                 fx=None, fy=None, cx=None, cy=None, mask_over=False):

        # Camera parameter
        if fx is None or fy is None:
            fx = self.default_focal
            fy = self.default_focal

        if cx is None or cy is None:
            cx = self.img_w / 2
            cy = self.img_h / 2

        # 6DoF object pose in camera coordinate
        # You can skip this and apply directly on the input mesh
        if rot is None:
            rot = np.eye(3)
        if t is None:
            t = np.zeros(3)
        transform = np.zeros([4, 4])
        transform[:3, :3] = rot
        transform[:3, -1] = t
        fuze_trimesh.apply_transform(transform)

        # OpenGL convention
        transform = trimesh.transformations.rotation_matrix(
            np.radians(180), [1, 0, 0])
        fuze_trimesh.apply_transform(transform)

        mesh = pyrender.Mesh.from_trimesh(fuze_trimesh)
        scene = pyrender.Scene(ambient_light=(0.5, 0.5, 0.5))
        scene.add(mesh)

        camera = pyrender.IntrinsicsCamera(fx=fx, fy=fy, cx=cx, cy=cy, zfar=3000)
        camera_pose = np.eye(4)
        scene.add(camera, pose=camera_pose)

        # Render (reuses self.renderer)
        color, rend_depth = self.renderer.render(scene, flags=pyrender.RenderFlags.RGBA)
        color = color.astype(np.uint8)

        if image is None:
            return color

        valid_mask = (rend_depth > 0)[:, :, None]
        output_img = (color[:, :, :3] * valid_mask +
                      (1 - valid_mask) * image)

        if mask_over:
            mask = np.zeros([self.img_h, self.img_w, 3])
            mask[:, :, 1] = 250
            alpha = 0.3
            mask = alpha * mask + (1 - alpha) * image
            overlay = mask * valid_mask + image * (1 - valid_mask)
            overlay = overlay.astype(np.uint8)
            return output_img, overlay

        else:
            return output_img

    def render_scene(self, meshes, Rs, ts, K, image=None, return_bboxes=False):
        fx, fy = K[0, 0], K[1, 1]
        cx, cy = K[0, 2], K[1, 2]

        scene = pyrender.Scene(ambient_light=(0.8, 0.8, 0.8, 1.0))
        flip = trimesh.transformations.rotation_matrix(np.radians(180), [1, 0, 0])

        for i, mesh_orig in enumerate(meshes):
            # Copy mesh to avoid modifying the original
            mesh = mesh_orig.copy()
            transform = np.zeros([4, 4])
            transform[:3, :3] = Rs[i]
            transform[:3, -1] = ts[i]
            mesh.apply_transform(transform)
            # OpenGL convention
            mesh.apply_transform(flip)
            scene.add(pyrender.Mesh.from_trimesh(mesh))

        camera = pyrender.IntrinsicsCamera(fx=fx, fy=fy, cx=cx, cy=cy, zfar=3000)
        scene.add(camera, pose=np.eye(4))

        for pos in [[0, -1, 1], [0, 1, 1], [1, 1, 2]]:
            light = pyrender.DirectionalLight(color=[1.0, 1.0, 1.0], intensity=1.0)
            light_pose = np.eye(4)
            light_pose[:3, 3] = pos
            scene.add(light, pose=light_pose)

        # Reuse the single renderer/context instead of creating a new one each call.
        color, rend_depth = self.renderer.render(scene, flags=pyrender.RenderFlags.RGBA)

        color = color.astype(np.uint8)
        enhancer = ImageEnhance.Contrast(Image.fromarray(color))
        color = enhancer.enhance(1.2)
        rgba = np.array(color, dtype=np.uint8)
        rgb = rgba[:, :, :3]
        valid_mask = (rend_depth > 0)[:, :, None]

        if return_bboxes:
            bboxes = []
            for i, mesh_orig in enumerate(meshes):
                # Apply pose to vertices
                vertices = mesh_orig.vertices  # (N, 3)
                vertices_cam = (Rs[i] @ vertices.T).T + ts[i]  # (N, 3)

                # Project to image plane
                x = vertices_cam[:, 0] / vertices_cam[:, 2] * fx + cx
                y = vertices_cam[:, 1] / vertices_cam[:, 2] * fy + cy

                # Clamp to image boundaries
                x = np.clip(x, 0, self.img_w - 1)
                y = np.clip(y, 0, self.img_h - 1)

                # Bounding box in [x, y, w, h] format
                x_min, x_max = x.min(), x.max()
                y_min, y_max = y.min(), y.max()
                bboxes.append(np.array([x_min, y_min, x_max - x_min, y_max - y_min]))

            bboxes = np.stack(bboxes, axis=0)  # (n_objects, 4)

        if image is None and return_bboxes:
            return rgb, rend_depth, np.squeeze(valid_mask), bboxes
        elif image is None and not return_bboxes:
            return rgb, rend_depth, np.squeeze(valid_mask)
        elif image is not None and return_bboxes:
            output_img = (rgb * valid_mask + (1 - valid_mask) * image)
            return output_img.astype(np.uint8), rend_depth, np.squeeze(valid_mask), bboxes
        else:
            output_img = (rgb * valid_mask + (1 - valid_mask) * image)
            return output_img.astype(np.uint8), rend_depth, np.squeeze(valid_mask)

    def render_one(self, R, t, K, mesh_orig, image=None):
        fx, fy = K[0, 0], K[1, 1]
        cx, cy = K[0, 2], K[1, 2]

        mesh = mesh_orig.copy()
        transform = np.zeros([4, 4])
        transform[:3, :3] = R
        transform[:3, -1] = t
        mesh.apply_transform(transform)
        transform = trimesh.transformations.rotation_matrix(np.radians(180), [1, 0, 0])
        mesh.apply_transform(transform)

        scene = pyrender.Scene(ambient_light=(0.8, 0.8, 0.8, 1.0))
        mesh = pyrender.Mesh.from_trimesh(mesh)
        scene.add(mesh)
        camera = pyrender.IntrinsicsCamera(fx=fx, fy=fy, cx=cx, cy=cy, zfar=3000)
        scene.add(camera, pose=np.eye(4))

        for pos in [[0, -1, 1], [0, 1, 1], [1, 1, 2]]:
            light = pyrender.DirectionalLight(color=[1.0, 1.0, 1.0], intensity=1.0)
            light_pose = np.eye(4)
            light_pose[:3, 3] = pos
            scene.add(light, pose=light_pose)

        # Reuse the single renderer/context
        color, rend_depth = self.renderer.render(scene, flags=pyrender.RenderFlags.RGBA)

        color = color.astype(np.uint8)
        enhancer = ImageEnhance.Contrast(Image.fromarray(color))
        color = enhancer.enhance(1.2)
        rgba = np.array(color, dtype=np.uint8)
        rgb = rgba[:, :, :3]
        valid_mask = (rend_depth > 0)[:, :, None]

        if image is None:
            return rgb, rend_depth, np.squeeze(valid_mask)
        else:
            output_img = (rgb * valid_mask + (1 - valid_mask) * image)
            return output_img.astype(np.uint8), rend_depth, np.squeeze(valid_mask)