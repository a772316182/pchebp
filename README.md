# PchebP

> Official Code of paper 'PCHEBP: Plug-and-Play Imperceptible Perturbation Purifier on 3D Point Cloud Classifiers'
> The full paper will be available soon

## 💾 Installation

Before you begin, please ensure you have the following packages installed. You can typically install them using `pip`.

- `python==3.9.21`
- `pytorch==2.4.0`
- `pytorch-cuda==11.8`
- `torch-geometric==2.6.1`
- `pygsp2==2.0.6`
- `open3d==0.19.0`
- `pytorch3d==0.7.8`

-----

## 📂 Data Setup

The project relies on the following data structure:

- **Adversarial Examples**: Generated adversarial examples are stored in the `./attacked_data/` directory.

- **Pre-trained Models**: Our pre-trained model checkpoints are located in the `./ckpt/` directory.

- **Clean Data**: Due to its large size, the clean dataset is not included in the repository. Could you please download
  it from the link below and place the contents into a `./data/` directory

    - [**Download Clean Data from Google Drive
      **](https://drive.google.com/file/d/1BUP46fXOlLVeGKa7PT1CtBEi3s0HGHUi/view?usp=sharing)

-----

## ▶️ Usage

Here are the commands to run the evaluation scripts for the different models.

#### To evaluate PchebP:

```shell
# For the new version
python protocols/defenders/run_pchebp.py
```

#### To evaluate PFourierP:

```shell
python protocols/defenders/run_pfourierp.py
```
