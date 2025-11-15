import streamlit as st
import numpy as np 
import cv2
import tempfile

##help functions 
def convert_color(image):
    return cv2.cvtColor(image,cv2.COLOR_BGR2RGB)


## GUI
st.title("Object Tracking App ")
st.text("this application tracks moving objects in a video using backgound subtration")
uploaded_file=st.file_uploader("Upload a video",type=["mp4","avi","mov"])

if uploaded_file is not None:
    tfile=tempfile.NamedTemporaryFile(delete=False)
    tfile.write(uploaded_file.read())
    tfile.close()
    
    captures=cv2.VideoCapture(tfile.name)


    if not captures.isOpened():
        st.error(" !!Error: could not open video. ")

    else:
        st.success("Video uploaded successfully. Processing......")
        col1,col2=st.columns(2)
        with col1:
            st.subheader("Original Frame")
            original_frame_placeholder=st.empty()
        with col2:
            st.subheader("Foreground Mask")
            fg_frame_placeholder=st.empty()

        background_sub=cv2.createBackgroundSubtractorMOG2()

        while captures.isOpened():
            ret,frame=captures.read()
            if not ret:
                break

            fg_mask=background_sub.apply(frame)
            contours, _=cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for contour in contours:
                if cv2.contourArea(contour)>500:
                    x,y,w,h=cv2.boundingRect(contour)
                    cv2.rectangle(frame,(x,y),(x+w , y+h) , (0,0,255),1)

            original_frame_placeholder.image(convert_color(frame),channels="RGB")
            fg_frame_placeholder.image(fg_mask,channels="GRAY")

        captures.release()
        st.success("Processing Completed. ")

        


            



