# video frames cropped to the middle 540x720 (keeps the optical centre centred) then scaled to the stills' size
import cv2,json
c=cv2.VideoCapture('in/clip.mp4');F=[];
while 1:
  ok,f=c.read()
  if not ok:break
  F.append(f)
idx=[0,50,75,90,105,120,135,150,165,185,210,239]
for i in idx: cv2.imwrite(f'fr/v{i:03d}.png',cv2.resize(F[i][:,370:910],(1728,2304),interpolation=cv2.INTER_CUBIC))
for n in('front','side'): cv2.imwrite(f'fr/{n}.png',cv2.imread(f'in/{n}.jpg'))
