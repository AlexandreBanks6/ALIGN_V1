# Freehand Ultrasound Probe Guidance

## Dependencies

* It recommended to first create a fresh conda environment
* Python 3.7 : `conda install python=3.7`
* [PyTorch 1.0](https://pytorch.org/)
* [TensorboardX](https://github.com/lanpa/tensorboardX) : `pip install tensorboardX` (doesn't need tensorflow)
* pulsepytools:

```
conda install python=3.7 pyyaml numpy scipy matplotlib  
conda install -c conda-forge opencv=3.4.2  
git clone -b feat-pulsedata-extension --single-branch https://ibme-gitcvs.eng.ox.ac.uk/biomedia-pulse/pulsepytools.git  
pip install ./pulsepytools  
```

## Training

    python train.py