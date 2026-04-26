import cv2
from deepface import DeepFace
#import mediapipe as mp

camera = cv2.VideoCapture(1)

#Creating Face Detection Object
#faceDetection = mp.solutions.face_detection.FaceDetection(0.5)
#faceDrawing = mp.solutions.drawing_utils

while True:
    status, frame = camera.read()

    if not status:
        print('No frames Available')
        break

#    rgbFrame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    try:
        #Emotion Detection
        result = DeepFace.analyze(frame, actions = ['emotion'], enforce_detection = False)
        emotion = result[0]['dominant_emotion']

        #Displaying Emotion
        cv2.putText(frame, f'Emotion: {emotion}', (50, 50), cv2.FONT_HERSHEY_PLAIN, 2, (0, 0, 255), 2)

    except Exception as e:
        print(f'Error: {e}')

#   Detection of Faces
#   result = faceDetection.process(rgbFrame)

#    Drawing Detected Faces
#    for face in  result.detections:
#        for detection in result.detections:
#            faceDrawing.draw_detection(frame, detection)

    cv2.imshow('Face Detection', frame)

    if cv2.waitKey(1) == ord('q'):
        break    

camera.release()
cv2.destroyAllWindows()
