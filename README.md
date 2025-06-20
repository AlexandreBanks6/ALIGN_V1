# Summary
This repository contains a collection of classes and scripts for annotation, pre-processing, and visualization of multi-modal obstetric ultrasound data as well as a framework and preliminary models for training automatic ultrasound probe guidance networks. This is the main repository of the ALIGN (_Automated Localization for Image GuidaNce in fetal ultrasound_) project — an international collaboration between Dr. Tim Salcudean's group at the University of British Columbia Robotics and Control Laboratory and Dr. Alison Noble's group at the University of Oxford. The goal of this project and code is to automatically predict ultrasound probe 6DOF pose (rotation and translation) to guide novices to standard planes during fetal biometry scans. The input data modalities include DOF pose of the probe (rotation/translation), gyroscope data, accelerometer data and patient-probe interaction forces. A depth map, calibrated stereo infrared video, and calibrated monocular RGB stream of the scan area are also included in the accompanying dataset, but these are not currently used in this iteration of the model. This data can be requested from the author of this repository, Alexandre Banks Gadbois (see contact below), or Dr. Alison Noble and Dr. Tim Salcudean.

# Author & Contact Information

*Author:* Alexandre L. Banks Gadbois

*Email:* alexandre_banksgadbois@hms.harvard.edu or abanksga@unb.ca

*Affiliations:* Harvard University, University of British Columbia (Robotics and Control Laboratory; Dr. Septimiu Salcudean), University of Oxford (Noble Group Dr. Alison Noble)

# Using & Running the Code
Below is a diagram summarizing the different scripts, classes, and subdirectories and their functionalities.

![](https://github.com/AlexandreBanks6/ALIGN_V1/blob/main/demoImages/ALIGN_CodeOrganization.png)

Important notes on these scripts and classes are listed below:

### SequenceExtraction.py

Run this script to annotate the US frame number at the start and end of each sequence of motions leading to a standard plane. It will save the start and end in a .yaml that is saved in the same repository of the rest of the data for that scan. 
Here we see an example of the .yaml, where each standard plane name is followed by the start US frame number (when the sonographer starts to move towards that standard plane - also when sonographer unfreezes the screen from the prior standard plane) and the end US frame number, which is the frame number when the sonographer freezes the image. 

![](https://github.com/AlexandreBanks6/ALIGN_V1/blob/main/demoImages/FrameAnnotationYaml.png)

### Preprocessing.py

Run this to change the ultrasound probe pose from cam_T_appendage to mom_T_probe as shown in the following image:

![](https://github.com/AlexandreBanks6/ALIGN_V1/blob/main/demoImages/ImportantTransformations.png)

This script also converts the raw IMU readings to acceleration in m/s^2 and gyroscope in degrees/second. It also runs optical character recognition to remove metadata from the ultrasoung images. The preprocessed force, pose, and IMU readings along with the time stamp and ultrasounf frames numbers are saved to a file preprocessed.csv in the same directory as the scan data (see below). Ultrasound frames corresponding to the period of time when the sonographer is moving to a standard plane (as indicated by the FrameSeq.yaml obtained from SequenceExtraction.py) are saved in the usframes/ directory of in the same directory as the scan data.

![](https://github.com/AlexandreBanks6/ALIGN_V1/blob/main/demoImages/DataDirectory.png)

### Registration.py

Solves for the rigid cam_T_mom registration transform based on two sweeps (pelvis -> fundus and right lateral -> left lateral) using a geometric + RANSAC approach. This could be updated to update the cam_T_mom registration using the point cloud from the depth map of the Intel RealSense data if the mother is moving. Below is an example of a signal after interpolating NaNs -> uniformly resampling (at 100 Hz) -> low pass filtering (5 Hz cut-off) -> downsampling at 20 Hz. Note that the original signal has a variable sample rate in the time domain, but is roughly ~30 Hz.


### ALIGNDataset.py

This is an optimized class to efficiently extract, reject, interpolate, filter and re-sample multi-modal data (images and pose,force and imu signals). This can be initialized (init) prior to model training, and then indexing its object will invoke the getitem method to extract sequences of data for any given standard plane. An explanation of the input parameters to the class is described after the init() method, please refer to this description. Re-sampling the signals satisfy the nyquist law that the sampling rate >= 2*signal freq. This class also applies various types of signal normalization to ensure the input signals to the model are within similar ranges.

Below is an example of the raw signal and the signal at various stages of processing within the init() method of the ALIGNDataset class:

![](https://github.com/AlexandreBanks6/ALIGN_V1/blob/main/demoImages/FilteredSignal.png)

Below is an example of the raw translation, force, accelerometer and gyroscope data without normalization.

![](https://github.com/AlexandreBanks6/ALIGN_V1/blob/main/demoImages/DataWithoutNormalization.png)

This is an example of the signals with normalization (linearization using (X-X_min)/(X_max-X_min)).

![](https://github.com/AlexandreBanks6/ALIGN_V1/blob/main/demoImages/DataWithLinearization.png)

### main.ipynb
The primary notebook for interfacing with the ALIGNDataset class and the model classes to adjust parameters to train and test the models. Defines the dataset split, loads in the data, sets up the model (and parameters, intializes the optimizer and configures the loss functions.

### dataVisualizationTest.ipynb
A jupyter notebook with lots of blocks that can be run to visualize the data.

# Installation
1. _Visual Studio Code_
   - [https://code.visualstudio.com/download](https://code.visualstudio.com/download)
   - Install the Jupyter, Pylance, Python and Python Debugger extensions
2. _Python_
   - [https://www.python.org/downloads/release/python-31016/](https://www.python.org/downloads/release/python-31016/)
   - We used Python 3.10.16 => Version number is important
   - Create a virtual environment with:
     ```
     python -m venv C:\path\to\new\virtual\environment
     ```
3. _pip_
  ```
  python -m pip install -U pip
  ```
4. _requirements.txt_
   - CD to ALIGN_V1 directory
   - Activate the virtual environment created in step 2. with:
     ```
     <venvdirectory>\Scripts\activate
     ```
   - Install the packages with:
     ```
     pip install -r requirements.txt
     ```

# Platform compatability
Currently this code is only compatable with Windows 11 platforms, but it should be portable to Linux by changing the way the file path names are handled (using os.join instead of explicitly defining '//' in the file paths).

# License

This work is protected under the [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) license.
