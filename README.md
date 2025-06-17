# Summary
This repository contains a collection of classes and scripts for annotation, pre-processing, and visualization of multi-modal obstetric ultrasound data as well as a framework and preliminary models for training automatic ultrasound probe guidance networks. This is the main repository of the ALIGN (_Automated Localization for Image GuidaNce in fetal ultrasound_) project — an international collaboration between Dr. Tim Salcudean's group at the University of British Columbia Robotics and Control Laboratory and Dr. Alison Noble's group at the University of Oxford. The goal of this project and code is to automatically predict ultrasound probe 6DOF pose (rotation and translation) to guide novices to standard planes during fetal biometry scans. The input data modalities include DOF pose of the probe (rotation/translation), gyroscope data, accelerometer data and patient-probe interaction forces. A depth map, calibrated stereo infrared video, and calibrated monocular RGB stream of the scan area are also included in the accompanying dataset, but these are not currently used in this iteration of the model. This data can be requested from the author of this repository, Alexandre Banks Gadbois (see contact below), or Dr. Alison Noble and Dr. Tim Salcudean.

# Author & Contact Information

*Author:* Alexandre L. Banks Gadbois

*Email:* alexandre_banksgadbois@hms.harvard.edu

*Affiliations:* Harvard University, University of British Columbia (Robotics and Control Laboratory; Dr. Septimiu Salcudean), University of Oxford (Noble Group Dr. Alison Noble)

# Using & Running the Code
Below is a diagram summarizing the different scripts, classes, and subdirectories and their functionalities.

![](https://github.com/AlexandreBanks6/ALIGN_V1/blob/main/demoImages/ALIGN_CodeOrganization.png)

Important notes on these scripts and classes are listed below:

**SequenceExtraction.py**

Run this script to annotate the US frame number at the start and end of each sequence of motions leading to a standard plane. It will save the start and end in a .yaml that is saved in the same repository of the rest of the data for that scan. 
Here we see an example of the .yaml, where each standard plane name is followed by the start US frame number (when the sonographer starts to move towards that standard plane - also when sonographer unfreezes the screen from the prior standard plane) and the end US frame number, which is the frame number when the sonographer freezes the image. 

![](https://github.com/AlexandreBanks6/ALIGN_V1/blob/main/demoImages/FrameAnnotationYaml.png)

**Preprocessing.py**

Run this to change the ultrasound probe pose from cam_T_appendage to mom_T_probe as shown in the following image:

![](https://github.com/AlexandreBanks6/ALIGN_V1/blob/main/demoImages/ImportantTransformations.png)

This script also changes the raw IMU readings to acceleration in m/s^2 and gyroscope in degrees/second. It also runs optical character recognition to remove metadata from the ultrasoung images. The preprocessed force, pose, and IMU readings along with the time stamp and ultrasounf frames numbers are saved to a file preprocessed.csv in the same directory as the scan data (see below). Ultrasound frames corresponding to the period of time when the sonographer is moving to a standard plane (as indicated by the FrameSeq.yaml obtained from SequenceExtraction.py) are saved in the usframes/ directory of in the same directory as the scan data.

![](https://github.com/AlexandreBanks6/ALIGN_V1/blob/main/demoImages/DataDirectory.png)





# Installation


# License

This work is protected under the [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) license.
