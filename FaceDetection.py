import cv2
import time
import os
import numpy as np
from datetime import datetime
from collections import defaultdict

# ── Optional imports ──────────────────────────────────────────────────────────
try:
    import mediapipe as mp
    MP_AVAILABLE = True
    mp_hands    = mp.solutions.hands
    mp_drawing  = mp.solutions.drawing_utils
    mp_styles   = mp.solutions.drawing_styles
    hands_model = mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.7,
                                  min_tracking_confidence=0.6)
except ImportError:
    MP_AVAILABLE = False
    print("[WARN] mediapipe not installed — hand detection disabled. Run: pip install mediapipe")

# ── Object detection (MobileNet-SSD via OpenCV DNN) ───────────────────────────
OBJ_AVAILABLE = False
net = None
COCO_CLASSES = [
    "background","person","bicycle","car","motorcycle","airplane","bus","train",
    "truck","boat","traffic light","fire hydrant","stop sign","parking meter",
    "bench","bird","cat","dog","horse","sheep","cow","elephant","bear","zebra",
    "giraffe","backpack","umbrella","handbag","tie","suitcase","frisbee","skis",
    "snowboard","sports ball","kite","baseball bat","baseball glove","skateboard",
    "surfboard","tennis racket","bottle","wine glass","cup","fork","knife","spoon",
    "bowl","banana","apple","sandwich","orange","broccoli","carrot","hot dog",
    "pizza","donut","cake","chair","couch","potted plant","bed","dining table",
    "toilet","tv","laptop","mouse","remote","keyboard","cell phone","microwave",
    "oven","toaster","sink","refrigerator","book","clock","vase","scissors",
    "teddy bear","hair drier","toothbrush"
]
OBJ_PROTO  = "models/MobileNetSSD_deploy.prototxt"
OBJ_MODEL  = "models/MobileNetSSD_deploy.caffemodel"
if os.path.exists(OBJ_PROTO) and os.path.exists(OBJ_MODEL):
    net = cv2.dnn.readNetFromCaffe(OBJ_PROTO, OBJ_MODEL)
    OBJ_AVAILABLE = True
    print("[OK] Object detection model loaded")
else:
    print("[WARN] Object detection model not found — see README for download instructions")

# ── Cascades ──────────────────────────────────────────────────────────────────
face_cascade  = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')
eye_cascade   = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
smile_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_smile.xml')

# ── Camera ────────────────────────────────────────────────────────────────────
cam = cv2.VideoCapture(0)
cam.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

# ── Dirs ──────────────────────────────────────────────────────────────────────
os.makedirs("screenshots", exist_ok=True)
os.makedirs("recordings",  exist_ok=True)
os.makedirs("models",      exist_ok=True)

# ── State ─────────────────────────────────────────────────────────────────────
paused           = False
blur_mode        = False
show_landmarks   = True
show_stats       = True
night_mode       = False
mirror           = False
show_trails      = True
show_zoom        = True
show_hands       = True
show_objects     = True
recording        = False
sensitivity      = 5
obj_threshold    = 0.45
prev_time        = time.time()
face_count_hist  = []
session_total    = 0
video_writer     = None
screenshot_msg   = ""
screenshot_msg_t = 0

# ── Face tracker ──────────────────────────────────────────────────────────────
tracked_faces  = []
next_face_id   = 1
MAX_DIST       = 80
TRACK_TIMEOUT  = 15
face_trails    = defaultdict(list)
face_timers    = {}
face_alert     = {}
TRAIL_LEN      = 30
ALERT_FRAMES   = 20

COLORS = [
    (0,255,0),(0,200,255),(255,100,0),(180,0,255),
    (0,255,180),(255,200,0),(0,100,255),(255,60,120)
]
OBJ_COLOR  = (0, 165, 255)   # orange for objects
HAND_COLOR = (255, 50, 200)  # pink/magenta for hands

# ── Helpers ───────────────────────────────────────────────────────────────────
def is_blurry(gray, threshold=80):
    return cv2.Laplacian(gray, cv2.CV_64F).var() < threshold

def draw_label(img, text, pos, bg=(0,255,0), fg=(0,0,0), alpha=0.75):
    font, scale, thick = cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1
    (tw, th), _ = cv2.getTextSize(text, font, scale, thick)
    x, y = max(pos[0], 0), max(pos[1], th+6)
    H, W = img.shape[:2]
    x = min(x, W - tw - 10)
    overlay = img.copy()
    cv2.rectangle(overlay, (x, y-th-6), (x+tw+6, y+4), bg, -1)
    cv2.addWeighted(overlay, alpha, img, 1-alpha, 0, img)
    cv2.putText(img, text, (x+3, y), font, scale, fg, thick, cv2.LINE_AA)

def draw_rounded_rect(img, pt1, pt2, color, thickness=2, r=12):
    x1,y1 = pt1; x2,y2 = pt2
    cv2.line(img,(x1+r,y1),(x2-r,y1),color,thickness)
    cv2.line(img,(x1+r,y2),(x2-r,y2),color,thickness)
    cv2.line(img,(x1,y1+r),(x1,y2-r),color,thickness)
    cv2.line(img,(x2,y1+r),(x2,y2-r),color,thickness)
    cv2.ellipse(img,(x1+r,y1+r),(r,r),180,0,90,color,thickness)
    cv2.ellipse(img,(x2-r,y1+r),(r,r),270,0,90,color,thickness)
    cv2.ellipse(img,(x1+r,y2-r),(r,r), 90,0,90,color,thickness)
    cv2.ellipse(img,(x2-r,y2-r),(r,r),  0,0,90,color,thickness)

def draw_confidence_bar(img, x, y, w, value, color):
    filled = int(w * min(value, 1.0))
    cv2.rectangle(img,(x,y+2),(x+w,y+8),(50,50,50),-1)
    cv2.rectangle(img,(x,y+2),(x+filled,y+8),color,-1)

def assign_ids(faces):
    global tracked_faces, next_face_id
    centers = [(x+w//2, y+h//2) for (x,y,w,h) in faces]
    updated, used_track, used_det = [], set(), set()
    for di,(cx,cy) in enumerate(centers):
        best_id,best_dist,best_ti = None,MAX_DIST+1,-1
        for ti,(tx,ty,tid,_) in enumerate(tracked_faces):
            if ti in used_track: continue
            d = np.hypot(cx-tx,cy-ty)
            if d < best_dist: best_dist,best_id,best_ti = d,tid,ti
        if best_id is not None:
            updated.append((cx,cy,best_id,TRACK_TIMEOUT))
            used_track.add(best_ti); used_det.add(di)
    for di,(cx,cy) in enumerate(centers):
        if di not in used_det:
            nid = next_face_id; next_face_id += 1
            updated.append((cx,cy,nid,TRACK_TIMEOUT))
            face_timers[nid] = time.time()
            face_alert[nid]  = ALERT_FRAMES
    for ti,(tx,ty,tid,ttl) in enumerate(tracked_faces):
        if ti not in used_track and ttl > 1:
            updated.append((tx,ty,tid,ttl-1))
    tracked_faces = updated
    id_map = {}
    for di,(cx,cy) in enumerate(centers):
        for (tx,ty,tid,_) in tracked_faces:
            if abs(cx-tx)<2 and abs(cy-ty)<2:
                id_map[di]=tid; break
    return id_map

def get_emotion(has_smile, eye_count):
    if has_smile and eye_count >= 2:   return "Happy :)",   (0,220,100)
    if has_smile and eye_count < 2:    return "Winking ;)",  (0,200,255)
    if not has_smile and eye_count==0: return "Sleepy -_-",  (100,100,255)
    return "Neutral :|", (180,180,180)

def anonymize_face(roi):
    h,w = roi.shape[:2]
    small = cv2.resize(roi,(max(1,w//10),max(1,h//10)))
    return cv2.resize(small,(w,h),interpolation=cv2.INTER_NEAREST)

def draw_trail(img, fid, color):
    pts = face_trails[fid]
    for i in range(1,len(pts)):
        a = i/len(pts)
        c = tuple(int(ch*a) for ch in color)
        cv2.line(img,pts[i-1],pts[i],c,2,cv2.LINE_AA)

def draw_zoom_panel(img, roi, px, py, size=100):
    H,W = img.shape[:2]
    if roi.size==0: return
    zoom = cv2.resize(roi,(size,size))
    if px+size>W or py+size>H: return
    cv2.rectangle(img,(px-2,py-2),(px+size+2,py+size+2),(255,255,255),1)
    img[py:py+size, px:px+size] = zoom

# ── Hand helpers ──────────────────────────────────────────────────────────────
FINGER_TIPS = [4, 8, 12, 16, 20]   # thumb, index, middle, ring, pinky

def count_fingers(hand_landmarks, handedness):
    lm = hand_landmarks.landmark
    fingers = []
    # Thumb — compare x for left/right hand
    if handedness == "Right":
        fingers.append(1 if lm[4].x < lm[3].x else 0)
    else:
        fingers.append(1 if lm[4].x > lm[3].x else 0)
    # Other 4 fingers — tip y above pip y
    for tip in FINGER_TIPS[1:]:
        fingers.append(1 if lm[tip].y < lm[tip-2].y else 0)
    return fingers

def get_gesture(fingers):
    total = sum(fingers)
    if fingers == [0,0,0,0,0]: return "Fist"
    if fingers == [1,1,1,1,1]: return "Open Hand"
    if fingers == [0,1,1,0,0]: return "Peace V"
    if fingers == [0,1,0,0,0]: return "Point"
    if fingers == [1,0,0,0,1]: return "Rock On"
    if fingers == [1,1,0,0,0]: return "Gun"
    if fingers == [0,0,0,0,1]: return "Pinky"
    if total == 1: return "1 Finger"
    if total == 2: return "2 Fingers"
    if total == 3: return "3 Fingers"
    if total == 4: return "4 Fingers"
    return f"{total} Fingers"

def draw_hand(img, hand_landmarks, handedness_label, W, H):
    # skeleton
    mp_drawing.draw_landmarks(
        img, hand_landmarks, mp_hands.HAND_CONNECTIONS,
        mp_styles.get_default_hand_landmarks_style(),
        mp_styles.get_default_hand_connections_style()
    )
    fingers  = count_fingers(hand_landmarks, handedness_label)
    gesture  = get_gesture(fingers)
    finger_n = sum(fingers)
    # bounding box
    xs = [lm.x*W for lm in hand_landmarks.landmark]
    ys = [lm.y*H for lm in hand_landmarks.landmark]
    x1,y1 = int(min(xs))-10, int(min(ys))-10
    x2,y2 = int(max(xs))+10, int(max(ys))+10
    x1,y1 = max(x1,0), max(y1,0)
    x2,y2 = min(x2,W), min(y2,H)
    draw_rounded_rect(img,(x1,y1),(x2,y2),HAND_COLOR,2)
    draw_label(img, f'{handedness_label} Hand | {gesture} ({finger_n})', (x1,y1-4),
               bg=HAND_COLOR, fg=(255,255,255))

# ── Object detection helper ───────────────────────────────────────────────────
def detect_objects(img, threshold=0.45):
    if not OBJ_AVAILABLE or net is None: return []
    H, W = img.shape[:2]
    blob = cv2.dnn.blobFromImage(cv2.resize(img,(300,300)), 0.007843,
                                  (300,300), 127.5)
    net.setInput(blob)
    detections = net.forward()
    results = []
    for i in range(detections.shape[2]):
        conf = float(detections[0,0,i,2])
        if conf < threshold: continue
        idx  = int(detections[0,0,i,1])
        if idx >= len(COCO_CLASSES): continue
        label = COCO_CLASSES[idx]
        if label in ("background","person"): continue   # skip — face handles person
        box = detections[0,0,i,3:7] * np.array([W,H,W,H])
        x1,y1,x2,y2 = box.astype(int)
        results.append((label, conf, x1, y1, x2, y2))
    return results

# ── HUD ───────────────────────────────────────────────────────────────────────
def draw_hud(img, fps, stable_count, hand_count, obj_count, blurry,
             sensitivity, obj_threshold, paused, blur_mode, night_mode,
             mirror, recording, session_total, show_stats, msg, msg_t):
    H, W = img.shape[:2]
    ov = img.copy()
    cv2.rectangle(ov,(0,0),(W,44),(10,10,10),-1)
    cv2.addWeighted(ov,0.6,img,0.4,0,img)

    ts = datetime.now().strftime('%Y-%m-%d  %H:%M:%S')
    cv2.putText(img,f'FPS:{fps:.1f}',        (8,28),   cv2.FONT_HERSHEY_SIMPLEX,0.60,(0,255,100), 1,cv2.LINE_AA)
    cv2.putText(img,f'Faces:{stable_count}', (95,28),  cv2.FONT_HERSHEY_SIMPLEX,0.60,(0,220,255), 1,cv2.LINE_AA)
    cv2.putText(img,f'Hands:{hand_count}',   (195,28), cv2.FONT_HERSHEY_SIMPLEX,0.60,(255,50,200),1,cv2.LINE_AA)
    cv2.putText(img,f'Objs:{obj_count}',     (290,28), cv2.FONT_HERSHEY_SIMPLEX,0.60,(0,165,255), 1,cv2.LINE_AA)
    cv2.putText(img,f'Sens:{sensitivity}',   (375,28), cv2.FONT_HERSHEY_SIMPLEX,0.60,(255,200,0), 1,cv2.LINE_AA)
    cv2.putText(img,ts,                      (W-268,28),cv2.FONT_HERSHEY_SIMPLEX,0.56,(200,200,200),1,cv2.LINE_AA)

    bx = 455
    if night_mode:  draw_label(img,'NIGHT', (bx,28),bg=(0,0,160),  fg=(200,200,255)); bx+=68
    if mirror:      draw_label(img,'MIRROR',(bx,28),bg=(80,0,120), fg=(255,200,255)); bx+=72
    if recording:   draw_label(img,'● REC', (bx,28),bg=(0,0,200),  fg=(255,255,255)); bx+=62
    if blur_mode:   draw_label(img,'ANON',  (bx,28),bg=(0,0,180),  fg=(255,255,255)); bx+=55

    if blurry:
        cv2.putText(img,'BLURRY FRAME',(W//2-80,H-14),cv2.FONT_HERSHEY_SIMPLEX,0.7,(0,0,255),2,cv2.LINE_AA)
    if msg and msg_t > 0:
        cv2.putText(img,msg,(W//2-130,H//2+60),cv2.FONT_HERSHEY_SIMPLEX,0.9,(0,255,200),2,cv2.LINE_AA)

    hints = ('[Q]Quit [S]Shot [P]Pause [B]Anon [R]Rec [N]Night [M]Mirror '
             '[T]Trail [Z]Zoom [L]Land [H]Hands [O]Objects [I]Stats [+/-]Sens [,/.]ObjConf')
    cv2.putText(img,hints,(6,H-8),cv2.FONT_HERSHEY_SIMPLEX,0.32,(130,130,130),1,cv2.LINE_AA)

    if show_stats:
        px,py = W-215,52
        ov2 = img.copy()
        cv2.rectangle(ov2,(px-6,py-6),(W-6,py+130),(10,10,10),-1)
        cv2.addWeighted(ov2,0.55,img,0.45,0,img)
        cv2.putText(img,'SESSION STATS',         (px,py+16), cv2.FONT_HERSHEY_SIMPLEX,0.47,(255,200,0), 1,cv2.LINE_AA)
        cv2.putText(img,f'Face frames:{session_total}',(px,py+34), cv2.FONT_HERSHEY_SIMPLEX,0.42,(200,200,200),1,cv2.LINE_AA)
        cv2.putText(img,f'Unique IDs: {next_face_id-1}',(px,py+52), cv2.FONT_HERSHEY_SIMPLEX,0.42,(200,200,200),1,cv2.LINE_AA)
        cv2.putText(img,f'Hands now:  {hand_count}',   (px,py+70), cv2.FONT_HERSHEY_SIMPLEX,0.42,(200,200,200),1,cv2.LINE_AA)
        cv2.putText(img,f'Objs now:   {obj_count}',    (px,py+88), cv2.FONT_HERSHEY_SIMPLEX,0.42,(200,200,200),1,cv2.LINE_AA)
        cv2.putText(img,f'ObjConf:    {obj_threshold:.2f}',(px,py+106),cv2.FONT_HERSHEY_SIMPLEX,0.42,(200,200,200),1,cv2.LINE_AA)
        cv2.putText(img,f'Rec: {"ON" if recording else "OFF"}  Night: {"ON" if night_mode else "OFF"}',(px,py+124),cv2.FONT_HERSHEY_SIMPLEX,0.42,(200,200,200),1,cv2.LINE_AA)

# ── Main loop ─────────────────────────────────────────────────────────────────
frozen_frame = None
img          = None

while True:
    key = cv2.waitKey(1) & 0xFF

    if   key == ord('q'): break
    elif key == ord('p'):
        paused = not paused
        frozen_frame = img.copy() if img is not None else None
    elif key == ord('b'): blur_mode      = not blur_mode
    elif key == ord('l'): show_landmarks = not show_landmarks
    elif key == ord('i'): show_stats     = not show_stats
    elif key == ord('n'): night_mode     = not night_mode
    elif key == ord('m'): mirror         = not mirror
    elif key == ord('t'): show_trails    = not show_trails
    elif key == ord('z'): show_zoom      = not show_zoom
    elif key == ord('h'): show_hands     = not show_hands
    elif key == ord('o'): show_objects   = not show_objects
    elif key == ord('+') or key == ord('='): sensitivity   = min(15,  sensitivity+1)
    elif key == ord('-'):                    sensitivity   = max(1,   sensitivity-1)
    elif key == ord(','):                    obj_threshold = max(0.10, obj_threshold-0.05)
    elif key == ord('.'):                    obj_threshold = min(0.95, obj_threshold+0.05)
    elif key == ord('s') and img is not None:
        fname = os.path.join("screenshots",f'snap_{datetime.now().strftime("%Y%m%d_%H%M%S")}.png')
        cv2.imwrite(fname, img)
        screenshot_msg = "Screenshot saved!"; screenshot_msg_t = 40
        print(f'[Saved] {fname}')
    elif key == ord('r'):
        if not recording:
            vname = os.path.join("recordings",f'rec_{datetime.now().strftime("%Y%m%d_%H%M%S")}.avi')
            video_writer = cv2.VideoWriter(vname, cv2.VideoWriter_fourcc(*'XVID'), 20.0,(1280,720))
            recording = True; print(f'[REC started] {vname}')
        else:
            recording = False
            if video_writer: video_writer.release(); video_writer = None
            print('[REC stopped]')

    if paused:
        if frozen_frame is not None:
            disp = frozen_frame.copy()
            cv2.putText(disp,'PAUSED',(disp.shape[1]//2-55,disp.shape[0]//2),
                        cv2.FONT_HERSHEY_SIMPLEX,1.4,(0,0,255),3,cv2.LINE_AA)
            cv2.imshow('Vision Detection Suite', disp)
        continue

    ret, img = cam.read()
    if not ret: break
    if mirror: img = cv2.flip(img,1)

    H_img, W_img = img.shape[:2]
    gray = cv2.equalizeHist(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))

    if night_mode:
        night = np.zeros_like(img); night[:,:,1] = gray//2
        img = cv2.addWeighted(img,0.3,night,0.7,0)

    curr_time = time.time()
    fps = 1/(curr_time - prev_time + 1e-6)
    prev_time = curr_time
    blurry = is_blurry(gray)

    # ── Face detection ────────────────────────────────────────────────────────
    faces = face_cascade.detectMultiScale(gray,1.1,sensitivity,minSize=(60,60))
    face_count_hist.append(len(faces))
    if len(face_count_hist)>10: face_count_hist.pop(0)
    stable_count  = round(sum(face_count_hist)/len(face_count_hist))
    session_total += len(faces)
    id_map = assign_ids(faces)

    for i,(x,y,w,h) in enumerate(faces):
        fid = id_map.get(i,i+1)
        face_trails[fid].append((x+w//2,y+h//2))
        if len(face_trails[fid])>TRAIL_LEN: face_trails[fid].pop(0)

    if show_trails:
        for i,(x,y,w,h) in enumerate(faces):
            draw_trail(img, id_map.get(i,i+1), COLORS[(id_map.get(i,i+1)-1)%len(COLORS)])

    zoom_slot = 0
    for i,(x,y,w,h) in enumerate(faces):
        fid   = id_map.get(i,i+1)
        color = COLORS[(fid-1)%len(COLORS)]
        roi_gray  = gray[y:y+h, x:x+w]
        roi_color = img[y:y+h,  x:x+w]

        if face_alert.get(fid,0)>0:
            cv2.rectangle(img,(x-4,y-4),(x+w+4,y+h+4),(0,0,255),3)
            face_alert[fid]-=1

        if blur_mode:
            img[y:y+h,x:x+w] = anonymize_face(roi_color)
            draw_rounded_rect(img,(x,y),(x+w,y+h),color,2)
            draw_label(img,f'ID {fid} [ANON]',(x,y-4),bg=color); continue

        draw_rounded_rect(img,(x,y),(x+w,y+h),color,2)
        eye_count = 0
        if show_landmarks:
            for (ex,ey,ew,eh) in eye_cascade.detectMultiScale(roi_gray,1.1,10,minSize=(20,20))[:2]:
                cv2.rectangle(roi_color,(ex,ey),(ex+ew,ey+eh),(255,120,0),1)
                draw_label(roi_color,'Eye',(ex,ey-2),bg=(255,120,0),fg=(255,255,255))
                eye_count+=1
        has_smile = False
        if show_landmarks:
            smiles = smile_cascade.detectMultiScale(roi_gray,1.7,22,minSize=(25,25))
            if len(smiles):
                sx,sy,sw,sh=smiles[0]
                cv2.rectangle(roi_color,(sx,sy),(sx+sw,sy+sh),(0,200,255),1)
                draw_label(roi_color,'Smile',(sx,sy-2),bg=(0,200,255)); has_smile=True

        emotion,_ = get_emotion(has_smile,eye_count)
        draw_label(img,f'ID {fid}  {emotion}',(x,y-4),bg=color)
        draw_confidence_bar(img,x,y+h+2,w,min(1.0,(w*h)/60000),color)
        size_lbl = 'Close' if w*h>40000 else ('Mid' if w*h>15000 else 'Far')
        draw_label(img,size_lbl,(x+w-52,y+h+14),bg=(60,60,60),fg=(220,220,220))
        if fid in face_timers:
            draw_label(img,f'{int(time.time()-face_timers[fid])}s',(x,y+h+14),bg=(40,40,40),fg=(180,255,180))
        if show_zoom and roi_color.size>0:
            pz=110; py_z=52+zoom_slot*(pz+6)
            if py_z+pz<H_img:
                draw_zoom_panel(img,roi_color.copy(),8,py_z,pz)
                draw_label(img,f'ID {fid}',(8,py_z+pz+14),bg=color)
            zoom_slot+=1

    # ── Hand detection ────────────────────────────────────────────────────────
    hand_count = 0
    if show_hands and MP_AVAILABLE:
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        results = hands_model.process(rgb)
        if results.multi_hand_landmarks:
            hand_count = len(results.multi_hand_landmarks)
            for hlm, hinfo in zip(results.multi_hand_landmarks,
                                   results.multi_handedness):
                label = hinfo.classification[0].label
                draw_hand(img, hlm, label, W_img, H_img)

    # ── Object detection ──────────────────────────────────────────────────────
    obj_count = 0
    if show_objects and OBJ_AVAILABLE:
        objects = detect_objects(img, obj_threshold)
        obj_count = len(objects)
        for (label, conf, x1, y1, x2, y2) in objects:
            draw_rounded_rect(img,(x1,y1),(x2,y2),OBJ_COLOR,2)
            draw_label(img,f'{label} {conf:.0%}',(x1,y1-4),bg=OBJ_COLOR,fg=(255,255,255))
            draw_confidence_bar(img,x1,y2+2,max(x2-x1,1),conf,OBJ_COLOR)

    if screenshot_msg_t>0: screenshot_msg_t-=1
    else: screenshot_msg=""

    draw_hud(img,fps,stable_count,hand_count,obj_count,blurry,
             sensitivity,obj_threshold,paused,blur_mode,night_mode,
             mirror,recording,session_total,show_stats,screenshot_msg,screenshot_msg_t)

    if recording and video_writer:
        video_writer.write(cv2.resize(img,(1280,720)))

    cv2.imshow('Vision Detection Suite', img)

cam.release()
if video_writer: video_writer.release()
if MP_AVAILABLE: hands_model.close()
cv2.destroyAllWindows()
