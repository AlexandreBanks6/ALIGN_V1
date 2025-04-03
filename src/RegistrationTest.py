import Dataloader
from ParticipantRegistration import EllipsoidRegistration
import numpy as np

DATA_ROOT='E:\\ALIGN_PhantomData\\'


if __name__=='__main__':

    #Init the data loader
    data_loader_object=Dataloader.Dataloader(DATA_ROOT,ignore_bad_files=True,is_phantom=True)  
    
    
    #Loops for participants and increments to that participant using setParticipant
    for i in range(0,Dataloader.MAX_PHANTOM_PARTICIPANTS+1):
        is_data=data_loader_object.setParticipant() #Increments participant
        if is_data:
            print("Participant: "+data_loader_object.participant_directory)
            sweep1,sweep2=data_loader_object.readInitSweeps(10)

            #Cleans the sweeps (removes NaN's for now)
            sweep1,sweep2=data_loader_object.cleanAndFilter(sweep1,sweep2)

            #Init the ellipsoid registration class with the sweep data
            ellipsoid_registration_class=EllipsoidRegistration.EllipsoidRegistration(sweep1,sweep2)
            
            #********Nonlinear Optimization to Fit Ellipsoid*******
            #ellipsoid_params=ellipsoid_registration_class.jekelOptimizationFit()
            #ellipsoid_params=ellipsoid_params[0]
            #Shows the fit
            #ellipsoid_registration_class.plotEllipsoid(ellipsoid_params)

            #*********Fit Ellipsoid Using Polynomial Method************
            center,axes,inve=ellipsoid_registration_class.polynomialEllipsoidFit()
            ellipsoid_registration_class.plotPolynomialEllipsoid(center,axes,inve)



        else:
            break

