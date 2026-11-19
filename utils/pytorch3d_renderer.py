import torch
from PIL import Image
from pytorch3d.renderer import (
    PerspectiveCameras,
    AmbientLights,
    RasterizationSettings,
    MeshRenderer,
    MeshRasterizer,
    SoftPhongShader,
    BlendParams,
)

# see also https://github.com/facebookresearch/pytorch3d/issues/934

class Pytorch3dRenderer:
    def __init__(self, img_size=(480, 640), mesh_scale=0.001, device='cuda:0'):
        self.h, self.w = img_size
        self.mesh_scale = mesh_scale
        self.device = device
    
    @staticmethod
    def convert_to_pytorch3d_convention(R, t, K):
        """
        Convert LineMOD / OpenCV camera pose and intrinsics
        into PyTorch3D camera convention.

        Inputs:
            R: (3,3) rotation matrix (object -> camera, OpenCV convention)
            t: (3,)  translation vector in millimeters
            K: (3,3) camera intrinsic matrix

        Outputs:
            R: (1,3,3) rotation for PyTorch3D
            T: (1,3)   translation for PyTorch3D
            f: (1,2)   focal length (fx, fy) in pixels
            p: (1,2)   principal point (cx, cy) in pixels
        """

        # extract focal length and principal point
        f = torch.tensor((K[0, 0], K[1, 1]), dtype=torch.float32).unsqueeze(0)
        p = torch.tensor((K[0, 2], K[1, 2]), dtype=torch.float32).unsqueeze(0)

        # rotation and translation vector for OpenCV
        R = torch.tensor(R, dtype=torch.float32)
        t = torch.tensor(t, dtype=torch.float32) / 1000.0 # convert mm to meters

        # homogeneous 4x4 object-to-camera transformation
        Rt = torch.zeros((4, 4))
        Rt[3, 3] = 1
        Rt[:3, :3] = R
        Rt[:3, 3] = t

        # axis flip to convert OpenCV camera frame to PyTorch3D camera frame:
        #   X: right -> left
        #   Y: down -> up
        #   Z: forward -> forward
        Rz = torch.tensor([
            [-1, 0, 0, 0], 
            [0, -1, 0, 0], 
            [0, 0, 1, 0], 
            [0, 0, 0, 1]
        ], dtype=torch.float32)

        # Apply axis conversion in homogeneous space
        Rt = torch.matmul(Rz, Rt)

        # rotation and translation for PyTorch3D
        # transpose rotation because PyTorch3D uses row-vector convention
        R = Rt[:3, :3].transpose(0, 1)[None]

        # translation remains in camera coordinates
        T = Rt[:3, 3][None]

        return R, T, f, p

    def render_one(self, R, T, K, orig_mesh):
        """
        Render a LineMOD object mesh using PyTorch3D.

        Inputs:
            R, T: LineMOD object-to-camera pose
            K:    camera intrinsics
            mesh: PyTorch3D Meshes object
        """

        # convert LineMOD pose + intrinsics to PyTorch3D convention
        R, T, f, p = self.convert_to_pytorch3d_convention(R, T, K)

        # create PyTorch3D perspective camera
        camera = PerspectiveCameras(
            R=R, T=T, 
            focal_length=f, 
            principal_point=p, 
            image_size=((self.h, self.w),), 
            device=self.device, 
            in_ndc=False, # camera parameters are in screen space
        )

        # scale mesh vertices from millimeters to meters
        mesh = orig_mesh.clone()
        mesh.scale_verts_(self.mesh_scale)  # convert mm to meters

        # rasterizer configuration
        raster_settings = RasterizationSettings(
            image_size=(self.h, self.w),
            blur_radius=0.0,
            faces_per_pixel=1,
            max_faces_per_bin=mesh.faces_packed().shape[0],
            perspective_correct=True,
        )

        # rasterizer method
        rasterizer = MeshRasterizer(
            cameras=camera, 
            raster_settings=raster_settings
        )

        # simple ambient lighting (no directional shading)
        lights = AmbientLights(device=self.device)

        # blending parameters (background is black)
        blend_params = BlendParams(
            sigma=1e-4, gamma=1e-4, 
            background_color=(0.0, 0.0, 0.0)
        )

        # lighting mehtod
        shader = SoftPhongShader(
            device=self.device, 
            cameras=camera,
            lights=lights,
            blend_params=blend_params,
        )

        # assembling renderer
        renderer = MeshRenderer(
            rasterizer=rasterizer,
            shader=shader,
        )

        # render RGBA image
        rgba = renderer(mesh.to(self.device))
        rgb = (rgba[0, ..., :3].cpu().numpy() * 255).astype("uint8")

        depth = rasterizer(mesh.to(self.device)).zbuf.cpu().squeeze().numpy()
        mask = depth > 0

        return rgb, depth, mask
