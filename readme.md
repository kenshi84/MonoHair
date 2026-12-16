
# MonoHair:High-Fidelity Hair Modeling from a Monocular Video  <font color='red'> ( CVPR 2024 Oral ) </font> [[Projectpage](https://keyuwu-cs.github.io/MonoHair/ "Projectpage")] #
This repository is the official code for MonoHair. Give a monocular video, MonoHair reconstruct a high-fidelity 3D strand model. 

In this repository we also give some examples for reconstructing 3D hair from a monocular video or multi-view images.

- We generate 3D avatar using flame template and fit the flame coarse geometry using multiview images (only for real human capture), more details please check [DELTA](https://github.com/yfeng95/DELTA "Delta") 
- For coarse goemtry initialization, please check [Instant-NGP](https://github.com/NVlabs/instant-ngp "Instant-NGP").
- For hair exterior geometry synthesis, we propose patch-based multi-view optimization (PMVO) method, please check our [Paper](https://arxiv.org/abs/2403.18356 "MonoHair").
- For hair interior inference, please check [DeepMVSHair](https://dl.acm.org/doi/abs/10.1145/3550469.3555385 "DeepMVSHair").
- For strands generate, please also check our paper.

![](fig/results.png)



## Getting Started ##
Clone the repository and install requirements:

    git clone -b customize https://github.com/kenshi84/MonoHair.git --recursive
	cd MonoHair
	pyenv local 3.10
	python -m venv .venv
	source .venv/bin/activate
	pip install --upgrade pip
	pip install torch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 --index-url https://download.pytorch.org/whl/cu121
	pip install --no-build-isolation chumpy==0.70
	pip install \
	  fvcore==0.1.5.post20221221 commentjson==0.9.0 ConfigArgParse==1.10.2 cyclonedds==11.1.1 \
	  docutils==0.23.1 easydict==1.15 einops==0.8.2 face_alignment==1.5.0 face-detection-tflite==0.6.0 \
	  ghapi==2.1.5 imageio==2.38.0 insightface==2.2 ipdb==0.13.13 ipython==8.39.0 kornia==0.8.2 \
	  loguru==0.8.0 lpips==0.1.4 matplotlib==3.10.9 moderngl==5.13.0 nox==2026.10.20 \
	  numpy==1.26.4 ml-dtypes==0.5.4 onnxruntime==1.23.2 open3d==0.20.0 opencv-python==4.11.0.86 \
	  pandas==2.3.3 Pillow==12.3.0 pyntcloud==0.3.1 pyquaternion==0.9.9 pytest==9.2.0 \
	  PyYAML==6.0.5 Requests==2.28.1 rich==15.0.0 scipy==1.15.3 setuptools==79.0.1 \
	  scikit-image==0.25.2 sympy==1.14.0 tensorboardX==2.6.5 tensorflow==2.22.0 \
	  tensorflow-probability==0.25.0 termcolor==3.3.0 torchmetrics==1.9.0 torchviz==0.0.3 \
	  tqdm==4.70.2 trimesh==5.2.5 wandb==0.31.3 yacs==0.1.8
	pip install --no-index --no-cache-dir pytorch3d==0.7.5 -f https://dl.fbaipublicfiles.com/pytorch3d/packaging/wheels/py310_cu121_pyt210/download.html
	export TORCH_CUDA_ARCH_LIST="7.5;8.0;8.9"     # Covering T4, A100 and L4
	pip install --no-build-isolation git+https://github.com/NVlabs/tiny-cuda-nn/@3daa6e5b8b8e0fa17971a1a20acfbb3754494b38#subdirectory=bindings/torch
	python -m pip check
	python -c 'import numpy as np, torch; print(torch.from_numpy(np.zeros(1)).cuda().cpu().numpy())'

Keep NumPy on 1.x for PyTorch 2.1.0. To update an existing environment, reinstall the pinned versions of NumPy, ml-dtypes and opencv-python together.

Compile Instant-NGP with the active MonoHair interpreter. If CMake previously selected a different Python version, rerun the configure command below and rebuild the `pyngp` target. MonoHair's `run.py` finds the scripts and Python bindings relative to its own path.

	cd submodules/instant-ngp
	sudo apt install -y libxrandr-dev libxinerama-dev libxcursor-dev libxi-dev
	cmake . -B build \
	  -DCMAKE_BUILD_TYPE=RelWithDebInfo \
	  -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
	  -DPython_EXECUTABLE="$VIRTUAL_ENV/bin/python"
	cmake --build build --config RelWithDebInfo -j
	cd ../..
	python -B run.py --help

if you have problem with Instant-NGP compile. Please refer their [instruction](https://github.com/NVlabs/instant-ngp)

## Download assets ##
Download pretrained model for [MODNet](https://github.com/ZHKKKe/MODNet "MODNet"), [CDGNet](https://github.com/tjpulkl/CDGNet "CDGNet") and [face-parsing](https://github.com/zllrunning/face-parsing.PyTorch "face-parsing").

	# Download some pretrained model and data for avatar optimization.  
	# You should download pretrained model of CDGNet in thier repository, their are 
	# two kind of "LIP_epoch_149.pth", please download the one with a size of 300MB.
	bash fetch_pretrained_model.sh
    bash fetch_data.sh    #this will cost long time.

## Download examples ##
Download our example datas [One Driven](https://1drv.ms/f/s!AhfQmEHzY54Ya2gGaslXnM2IPCk?e=phk5me "One Driven"). For obtaining a certain results, we have run colmap and save the pretrained instant-ngp weight. Then you need to run the follow four steps to get the results. We also provide full results (include intermediate results) in full folder. You can use it to check the results of each step.  
**Tips:** Since the wig use the same unreal human head, we don't use flame (smplx) model as template and don't run multi-view bust fitting. 

## 3D Hair Reconstruction ##

	# Prepare data: instant-ngp intialization, segmentation, gabor filter etc. You skip this step if use our provided data.
    python prepare_data.py --yaml=configs/reconstruct/big_wavy1 

	# Hair exterior optimization
	python PMVO.py --yaml=configs/reconstruct/big_wavy1

	# Hair interior inference
	python infer_inner.py --yaml=configs/reconstruct/big_wavy1
	
	# Strands generation
	python HairGrow.py --yaml=configs/reconstruct/big_wavy1

## Visualization ##
Download our released program at  [One Driven](https://1drv.ms/f/s!AhfQmEHzY54Ya2gGaslXnM2IPCk?e=phk5me "One Driven") to visualize the results. 

    # First copy the output/10-16/full/connected_strands.hair to ../Ours/Voxel_hair
	cp data/case_name/output/10-16/full/connected_strands.hair data/case_name/ours/Voxel_hair

	# unzip VoxelHair_demo_v3.zip and click VoxelHair_v1.exe. 
	# Then click "Load Strands" to visualize the results. You also can use Blender to achieve realistic rendering.


## Test your own data ##
In our given examples, we ignored the steps of running colmap and training instant ngp. So if you want to test your own captured videos. Please refer to the [following steps](https://github.com/KeyuWu-CS/MonoHair/tree/master/video_preprocess).



## Citation ##

    @inproceedings{wu2024monohair,
	  title={MonoHair: High-Fidelity Hair Modeling from a Monocular Video},
	  author={Wu, Keyu and Yang, Lingchen and Kuang, Zhiyi and Feng, Yao and Han, Xutao and Shen, Yuefan and Fu, Hongbo and Zhou, Kun and Zheng, Youyi},
	  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
	  pages={24164--24173},
	  year={2024}
	}

## Acknowledgments ##
Here are some great resources we benefit from:

- [MODNet](https://github.com/ZHKKKe/MODNet "MODNet") and [CDGNet](https://github.com/tjpulkl/CDGNet "CDGNet") to segment hair.
- [Instant-NGP](https://github.com/NVlabs/instant-ngp "Instant-NGP") for coarse initizalization.
- [DELTA](https://github.com/yfeng95/DELTA "DELTA") for bust fitting.
  

## TO DO List ##
- [x] Upload full example data (before June.24)
- [x] Check version problem (before June.24)
- [x] Release visualization program (before June.30)
- [ ] Automatic method to add key_frame.json

