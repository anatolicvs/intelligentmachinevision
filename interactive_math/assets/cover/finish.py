"""Finish the book picture (ours): python finish.py, in the folder with book.png of render_book.py.

Fades the shadow to the border and writes cover-1200.webp, cover-600.webp (web site) and cover.jpg (README)."""
from PIL import Image
import numpy as np
b=Image.open('book.png').convert('RGBA'); a=np.asarray(b).astype(float); h,w=a.shape[:2]
y,x=np.mgrid[:h,:w]; d=np.minimum(np.minimum(x,w-1-x)/(.16*w),np.minimum(y,h-1-y)/(.05*h)).clip(0,1); f=d*d*(3-2*d)
al=a[...,3]; shadow=al<250                      # the book itself is opaque, only its shadow fades to the border
a[...,3]=np.where(shadow,al*f,al); b=Image.fromarray(a.astype('uint8'))
for n in (1200,600): b.resize((n,round(n*h/w)),Image.LANCZOS).save(f'cover-{n}.webp',quality=92,method=6)
o=Image.new('RGB',b.size,(255,253,246)); o.paste(b,(0,0),b); o.resize((1200,1280),Image.LANCZOS).save('cover.jpg',quality=93)
