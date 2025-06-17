# Summary
This repository contains a collection of classes and scripts for annotation, pre-processing, and visualization of multi-modal obstetric ultrasound data as well as a framework and preliminary models for training automatic ultrasound probe guidance networks. This is the main repository of the ALIGN (_Automated Localization for Image GuidaNce in fetal ultrasound_) project — an international collaboration between Dr. Tim Salcudean's group at the University of British Columbia Robotics and Control Laboratory and Dr. Alison Noble's group at the University of Oxford. The goal of this project and code is to automatically predict ultrasound probe 6DOF pose (rotation and translation) to guide novices to standard planes during fetal biometry scans. The input data modalities include DOF pose of the probe (rotation/translation), gyroscope data, accelerometer data and patient-probe interaction forces. A depth map, calibrated stereo infrared video, and calibrated monocular RGB stream of the scan area are also included in the accompanying dataset, but these are not currently used in this iteration of the model. This data can be requested from the author of this repository, Alexandre Banks Gadbois (see contact below), or Dr. Alison Noble and Dr. Tim Salcudean.

# Author & Contact Information

*Author:* Alexandre L. Banks Gadbois

*Email:* alexandre_banksgadbois@hms.harvard.edu

*Affiliations:* Harvard University, University of British Columbia (Robotics and Control Laboratory; Dr. Septimiu Salcudean), University of Oxford (Noble Group Dr. Alison Noble)

# Using & Running the Code
Below is a diagram summarizing the different scripts, classes, and subdirectories and their functionalities.

# Installation


# License

This work is protected under the [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) license.
