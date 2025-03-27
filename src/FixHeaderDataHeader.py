import Dataloader
from ParticipantRegistration import EllipsoidRegistration

DATA_ROOT='E:\\ALIGN_PhantomData\\'


if __name__=='__main__':

    #Init the data loader
    data_loader_object=Dataloader.Dataloader(DATA_ROOT,ignore_bad_files=False,is_phantom=False)
    
    #Loops for participants and increments to that participant using setParticipant
    for i in range(0,Dataloader.MAX_PHANTOM_PARTICIPANTS+1):
        is_data=data_loader_object.setParticipant() #Increments participant
        if is_data:
            data_loader_object.fixHeader()
        else:
            break