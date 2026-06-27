import cv2 as cv
from ultralytics import YOLO
import time
import os

model = YOLO('yolov8n-face.pt')
cam = cv.VideoCapture(0)

if not os.path.exists('screen_shot/'):
    os.makedirs('screen_shot')

while cam.isOpened():
    #start time
    start = time.time()

    ret,frame = cam.read()
    if not ret:
        break

    #run inference
    inf = model(frame,conf=0.5)
    boxes = inf[0].boxes
    num_of_faces = len(boxes)

    count = 0
    for box in boxes:
        #get coordinates, confidence score
        x1,y1,x2,y2 = map(int,box.xyxy[0])
        conf = box.conf[0]
        count+=1

        #draw rect
        cv.rectangle(frame,(x1,y1),(x2,y2),(0,0,255),2)
        cv.putText(
            frame,
            f'Conf:{conf:.2f},Face:{count}',
            (x1,y1-10),
            cv.FONT_HERSHEY_COMPLEX_SMALL,
            1,
            (0,255,255),
            1             
        )

    #num of faces
    cv.putText(
        frame,
        f'Number Of Faces Detected:{num_of_faces}',
        (0,20),
        cv.FONT_HERSHEY_COMPLEX_SMALL,
        1,
        (0,255,255),
        1             
    )

    #end time
    end = time.time()
    fps = 1/(end-start)
    #put fps on screen
    cv.putText(
        frame,
        f'Fps:{fps}',
        (0,40),
        cv.FONT_HERSHEY_COMPLEX_SMALL,
        1,
        (0,255,255),
        1             
    )

    #show video
    cv.imshow('video frame',frame)

    key =cv.waitKey(1) & 0XFF
    #quit
    if key == ord('q'):
        break
    #take screen shoot and save
    elif key == ord('s'):
        cv.imwrite('screen_shot/shot.jpg',frame)

cam.release()
cv.destroyAllWindows()

    

    