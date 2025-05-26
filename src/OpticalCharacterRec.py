import cv2
import easyocr
import numpy as np

class OCR:
    def __init__(self):
        self.reader=easyocr.Reader(['en'],gpu=True)

    def initSequence(self,us_frame,numbox_xmax,diff_thresh=1):
        '''
        us_frame: Entire ultrasound image
        numbox_xmax: value representing how far to right (x max) the strip of the image where the numbers are.
        These number locations can change frame-to-frame.
        diff_thresh: Threshold that we say the numbers in the numbox have changed (in pixels)
        '''
        #Gets text (that is permanent location) outside the strip with the numbers
        self.us_height,self.us_width=us_frame.shape
        image_outsidenumbox=us_frame[0:self.us_height,numbox_xmax:self.us_width]
        self.textregions_outsidenumbox=self.reader.readtext(image_outsidenumbox,min_size=1,text_threshold=0.2)

        self.past_imagenumbox=us_frame[0:self.us_height,0:numbox_xmax]
        self.textregions_insidenumbox=self.reader.readtext(self.past_imagenumbox,min_size=1,text_threshold=0.2)

        self.numbox_xmax=numbox_xmax
        self.diff_thresh=diff_thresh
        self.frame_count=0
    
    def updateTextRegionsInNumbox(self,us_frame):
        image_numbox=us_frame[0:self.us_height,0:self.numbox_xmax]

        #Checks if the image inside the number box region has changed at all
        image_diff=cv2.absdiff(image_numbox,self.past_imagenumbox)
        if np.mean(image_diff)>self.diff_thresh:
            self.textregions_insidenumbox=self.reader.readtext(image_numbox,min_size=1,text_threshold=0.2)
            self.past_imagenumbox=image_numbox.copy()

        #Re-runs on rest of image every twenty frames
        if self.frame_count>5: #Re-runs on entire image every ~1/6 second
        # Actually, run on every frame
            image_outsidenumbox=us_frame[0:self.us_height,self.numbox_xmax:self.us_width]
            self.textregions_outsidenumbox=self.reader.readtext(image_outsidenumbox,min_size=1,text_threshold=0.2)
            self.frame_count=0
        else:
            self.frame_count+=1

    def modifyTextRegions(self,us_frame):
        #Modifies the part of image outside numbox
        for (bbox, text, confidence) in  self.textregions_outsidenumbox:
            if confidence > 0.2:  # confidence threshold
                (top_left, top_right, bottom_right, bottom_left) = bbox
                #Modifies depending on the index of where the strip with numbers are
                # Shift coordinates back into full image space
                x1 = int(top_left[0] + self.numbox_xmax)
                y1 = int(top_left[1])
                x2 = int(bottom_right[0] + self.numbox_xmax)
                y2 = int(bottom_right[1])

                # Ensure the ROI is valid
                if x1 < x2 and y1 < y2:
                    #roi = us_frame[y1:y2, x1:x2]
                    #blurred = cv2.GaussianBlur(roi, (15, 15), 0)
                    us_frame[y1:y2, x1:x2] = 0 #Makes this part of image black

        #Modifies the part of image inside numbox
        for (bbox, text, confidence) in  self.textregions_insidenumbox:
            if confidence > 0.2:  # confidence threshold
                (top_left, top_right, bottom_right, bottom_left) = bbox
                x1 = int(top_left[0])
                y1 = int(top_left[1])
                x2 = int(bottom_right[0])
                y2 = int(bottom_right[1])

                # Ensure the ROI is valid
                if x1 < x2 and y1 < y2:
                    #roi = us_frame[y1:y2, x1:x2]
                    #blurred = cv2.GaussianBlur(roi, (15, 15), 0)
                    us_frame[y1:y2, x1:x2] = 0 #Makes this part of image black
            
        return us_frame