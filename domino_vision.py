"""사진에서 젠가, 기울기, 서 있는 젠가, 선을 찾는 계산 모음. domino.py 가 쓴다. 로봇은 움직이지 않는다.
길이는 mm, 각도는 도. 사진 좌표는 가운데가 원점(가로 오른쪽 +x, 세로 아래 +y)."""
import cv2, numpy as np
from dataclasses import dataclass, field

# ---------------- 현장에서 자로 재서 바꿀 숫자 -----------------
F_PX     = 565.0    # 렌즈 초점거리(px). 보내 준 사진에서 어림한 값. calibrate() 가 고쳐 줌
CAM_H    = 300.0    # 사진을 찍을 때 렌즈 ~ 판 표면 거리(mm). calibrate() 가 고쳐 줌
L, W, H1 = 75.0, 25.0, 15.0   # 젠가: 긴 쪽, 가로, 한 층 높이
GAP      = 35.0     # 그리퍼를 열었을 때 손가락 사이(mm). 열기/닫기만 됨
FT       = 15.0     # [추정] 손가락 한 개 두께(mm, 닫히는 방향)
FW       = 25.0     # [추정] 손가락 폭(mm, 젠가 긴 쪽 방향)
GRIP_IN  = 15.0     # 젠가 끝에서 잡는 중심까지(mm)
MARGIN   = 3.0      # 손가락 둘레 여유(mm)
FINGERS  = [(520,798),(750,798),(835,1024),(465,1024)]   # 1280x1024 사진에서 열린 손가락이 가리는 곳(px). 보내 준 사진에서 읽음
# ---------------------------------------------------------------

@dataclass
class Block:
    x: float; y: float; ang: float; layer: int; score: float; sides: tuple
    grips: list = field(default_factory=list)

def scale(layer=1): return F_PX/(CAM_H-H1*layer)          # 그 층 윗면에서 1 mm 가 몇 px

def plate_mask(img):
    """가장 큰 흰 판. 판 밖(나무 책상)은 여기서 전부 버린다."""
    hsv=cv2.cvtColor(img,cv2.COLOR_BGR2HSV)
    white=((hsv[...,1]<28)&(hsv[...,2]>200)).astype(np.uint8)
    white=cv2.morphologyEx(white,cv2.MORPH_CLOSE,np.ones((11,11),np.uint8))      # 판 두 장의 이음선을 메움
    white=cv2.morphologyEx(white,cv2.MORPH_OPEN,np.ones((5,5),np.uint8))
    h,w=white.shape; n,lab,st,_=cv2.connectedComponentsWithStats(white)
    if n<2: return np.zeros((h,w),np.uint8)
    # 사진 가운데에서 가장 가까운 큰 흰 영역
    best=max(range(1,n),key=lambda i:st[i,4]*np.exp(-np.min(np.hypot(*(np.argwhere(lab[::8,::8]==i)*8-[h/2,w/2]).T))/200) if (lab[::8,::8]==i).any() else 0)
    cs,_=cv2.findContours((lab==best).astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    # 손가락이나 가장자리 젠가가 판 모양을 파먹어도 되게 볼록하게 채운 뒤, 손가락 자리만 뺀다
    out=np.zeros((h,w),np.uint8); cv2.fillConvexPoly(out,cv2.convexHull(max(cs,key=cv2.contourArea)),1); out=cv2.erode(out,np.ones((9,9),np.uint8))
    cv2.fillPoly(out,[(np.array(FINGERS)*[w/1280,h/1024]).round().astype(np.int32)],0); return out

def block_mask(img,plate):
    """흰 판이 아닌 것 = 젠가. 색상(H)이 아니라 '파랑이 줄어든 정도'를 쓴다: 조명에 덜 흔들린다."""
    b=cv2.GaussianBlur(img,(3,3),0).astype(np.int16)
    yel=np.clip(np.maximum(b[...,2]-b[...,0],235-b[...,0]),0,255).astype(np.uint8)
    v=yel[plate>0]; t=float(np.clip(cv2.threshold(v,0,255,cv2.THRESH_OTSU)[0]*.7,18,30)) if v.size else 255
    m=((yel>t)&(plate>0)).astype(np.uint8)
    m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8)); return cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((11,11),np.uint8))    # 가는 이음선은 지움

def _line(len_px,ang,thick=1.6):
    r=int(len_px/2+3); k=np.zeros((2*r+1,2*r+1),np.float32); d=np.array([np.cos(ang),np.sin(ang)])*len_px/2
    p=lambda s:tuple(int(round(v*16)) for v in (r+s*d[0],r+s*d[1]))
    cv2.line(k,p(-1),p(1),1.0,max(1,int(round(thick))),cv2.LINE_AA,4); return k/k.sum()

def _shift(m,dx,dy): return cv2.warpAffine(m,np.float32([[1,0,-dx],[0,1,-dy]]),m.shape[::-1],flags=cv2.INTER_LINEAR)

def _grad(img):
    g=cv2.GaussianBlur(img,(0,0),1.0).astype(np.float32); return cv2.Scharr(g,-1,1,0)/16,cv2.Scharr(g,-1,0,1)/16

def _dir(gx,gy,ang,cap): return np.minimum(np.abs(gx*np.cos(ang)+gy*np.sin(ang)).max(2)/cap,1.0)

CAP=6.0   # 이 정도 밝기 변화면 '모서리가 확실하다'로 침
SHARP=.25  # 가장 또렷한 선에 딱 맞추는 정도

def detect(img,layers=(1,),min_side=.38,near=None):
    """크기를 아는 직사각형(75x25)을 모든 각도로 대 보고, 네 변이 모두 보이는 것만 남긴다.
    near: (x, y, 반지름) mm. 어디 있는지 이미 알 때 그 둘레만 자세히 봐서 빨리 끝낸다."""
    mask=block_mask(img,plate_mask(img))
    if mask.sum()<200: return [],mask
    ys,xs=np.nonzero(mask); pad=30; y0,y1,x0,x1=max(0,ys.min()-pad),ys.max()+pad,max(0,xs.min()-pad),xs.max()+pad
    roi=img[y0:y1,x0:x1]; mk=mask[y0:y1,x0:x1]
    hs=.4; sm=cv2.resize(roi,None,fx=hs,fy=hs,interpolation=cv2.INTER_AREA); smm=cv2.resize(mk.astype(np.float32),(sm.shape[1],sm.shape[0]),interpolation=cv2.INTER_AREA)
    gx,gy=_grad(sm); cand=[]
    for lay in layers:
        s=scale(lay)*hs
        for deg in np.arange(0,180,4.):
            a=np.radians(deg); u=np.array([np.cos(a),np.sin(a)]); v=np.array([-u[1],u[0]])
            el=cv2.dilate(_dir(gx,gy,a+np.pi/2,CAP),np.ones((3,3))); es=cv2.dilate(_dir(gx,gy,a,CAP),np.ones((3,3)))
            RL=cv2.filter2D(el,-1,_line(L*s*.92,a)); RS=cv2.filter2D(es,-1,_line(W*s*.86,a+np.pi/2))
            A=_shift(RL,*(v*W*s/2));B=_shift(RL,*(-v*W*s/2));C=_shift(RS,*(u*L*s/2));D=_shift(RS,*(-u*L*s/2))
            lo=np.minimum(np.minimum(A,B),np.minimum(C,D)); sc=(A+B+C+D)/8+lo/2
            sc[(lo<min_side*.8)|(smm<.5)]=0
            pk=(sc==cv2.dilate(sc,np.ones((9,9))))&(sc>.4)
            for y,x in np.argwhere(pk): cand.append((float(sc[y,x]),x/hs,y/hs,deg,lay))
    cand.sort(reverse=True); fgx,fgy=_grad(roi); out=[]
    if near is not None: cand=[c for c in cand if np.hypot((c[1]+x0-img.shape[1]/2)/scale(c[4])-near[0],(c[2]+y0-img.shape[0]/2)/scale(c[4])-near[1])<near[2]]
    for c in cand[:90]:
        # 이미 찾은 것과 거의 같은 자리면 건너뜀
        if any(np.hypot(c[1]-o[1],c[2]-o[2])<9 and abs((c[3]-o[3]+90)%180-90)<8 and o[4]==c[4] for o in out): continue
        r=_refine(fgx,fgy,mk,*c[1:])
        if r: out.append(r)
    out=[o for o in out if min(o[5])>min_side]; out.sort(reverse=True); keep=[]
    for o in out:
        if any(_overlap(o,k)>.12 for k in keep): continue
        keep.append(o)
    cx,cy=img.shape[1]/2,img.shape[0]/2; res=[]
    for sc,x,y,deg,lay,sd in keep:
        s=scale(lay); res.append(Block((x+x0-cx)/s,(y+y0-cy)/s,deg%180,lay,sc,sd))
    res+=_leftover_pairs(mask,res); return res,mask

def _leftover_pairs(mask,blocks):
    """이음선이 안 보여 못 가른 덩어리: 겉모양이 75x50 이면 나란히 붙은 두 조각으로 본다."""
    m=mask.copy(); out=[]
    for b in blocks:
        cv2.fillConvexPoly(m,cv2.convexHull(np.vstack([_px(m.shape,_corners(b.x,b.y,b.ang,L+4,W+4),h) for h in((b.layer-1)*H1,b.layer*H1)]).astype(np.float32)).astype(int),0)
    for c in cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
        (x,y),(w,h),a=cv2.minAreaRect(c); s=scale(1)
        if w<h: w,h,a=h,w,a+90
        if cv2.contourArea(c)>.88*w*h>0 and abs(w/s-L)<9 and abs(h/s-2*W)<9:
            v=np.array([-np.sin(np.radians(a)),np.cos(np.radians(a))])*W/2; p=(np.array([x,y])-np.array([m.shape[1],m.shape[0]])/2)/((scale(1)+scale(0))/2)   # 겉모양 가운데 = 윗면과 바닥의 중간
            out+=[Block(*map(float,p+v*k),a%180,1,.5,(.5,.5,.5,0.)) for k in(1,-1)]
    return out

def _corners(x,y,deg,l,w):
    a=np.radians(deg);u=np.array([np.cos(a),np.sin(a)]);v=np.array([-u[1],u[0]]);c=np.array([x,y])
    return np.array([c+u*l/2+v*w/2,c+u*l/2-v*w/2,c-u*l/2-v*w/2,c-u*l/2+v*w/2])

def _overlap(a,b):
    A,B=(_corners(o[1],o[2],o[3],L*scale(o[4]),W*scale(o[4])).astype(np.float32) for o in(a,b))
    return cv2.intersectConvexConvex(A,B)[0]/(L*W*scale(1)**2)

def _samp(m,p): return cv2.remap(m,p[...,0].astype(np.float32),p[...,1].astype(np.float32),cv2.INTER_LINEAR)

def _refine(gx,gy,mk,x,y,deg,lay,s=None,cover=True):
    s=s or scale(lay); best=None; tl=np.linspace(-.46,.46,41)*L*s; tw=np.linspace(-.42,.42,17)*W*s
    for rng,step,dr,ds in((5,1.5,3,1.),(1.5,.5,.8,.2)):
        bx,by,bd=(x,y,deg) if best is None else best[1:4]
        off=np.arange(-rng,rng+.01,step); OX,OY=np.meshgrid(off,off); OX=OX.ravel();OY=OY.ravel()
        for d in np.arange(bd-dr,bd+dr+.01,ds):
            a=np.radians(d);u=np.array([np.cos(a),np.sin(a)]);v=np.array([-u[1],u[0]]);S=[];Z=[]
            for n,t,dirv,half,na in((v,tl,u,W*s/2,a+np.pi/2),(-v,tl,u,W*s/2,a+np.pi/2),(u,tw,v,L*s/2,a),(-u,tw,v,L*s/2,a)):
                P=np.stack([bx+OX[:,None]+n[0]*half+dirv[0]*t[None],by+OY[:,None]+n[1]*half+dirv[1]*t[None]],-1)
                c,sn=np.cos(na),np.sin(na); g=np.abs(_samp(gx,P)*c+_samp(gy,P)*sn).max(2)
                S.append(np.minimum(g/CAP,1).mean(1)); Z.append(np.minimum(g/30,1).mean(1))
            S=np.array(S); sc=S.mean(0)/2+S.min(0)/2+SHARP*np.mean(Z,0); i=int(sc.argmax())
            if best is None or sc[i]>best[0]: best=(float(sc[i]),float(bx+OX[i]),float(by+OY[i]),float(d),lay,tuple(float(round(z,2)) for z in S[:,i]))
    if not cover: return best
    q=np.zeros(mk.shape,np.uint8); cv2.fillConvexPoly(q,_corners(*best[1:4],L*s*.9,W*s*.8).round().astype(int),1)
    n=q.sum(); return best if n and mk[q>0].mean()>.97 else None

# ---------------- 잡을 수 있는가 / 막혔으면 어디를 밀까 -----------------
def _px(img_shape,pts,h_mm):  # 판 위 높이 h_mm 에 있는 점 -> 픽셀
    s=F_PX/(CAM_H-h_mm); return np.asarray(pts)*s+np.array([img_shape[1]/2,img_shape[0]/2])

def _others(mask,b,blocks):
    """b 자신의 옆면까지 지운 나머지 = 손가락이 닿으면 안 되는 곳"""
    hull=np.vstack([_px(mask.shape,_corners(b.x,b.y,b.ang,L+3,W+3),h) for h in((b.layer-1)*H1,b.layer*H1)])
    m=mask.copy(); cv2.fillConvexPoly(m,cv2.convexHull(hull.astype(np.float32)).astype(int),0)
    if b.layer>1:      # 윗층이면 아래층은 지나가도 됨: 같은 층 것만 남김
        m[:]=0
        for o in blocks:
            if o is not b and o.layer>=b.layer: cv2.fillConvexPoly(m,_px(mask.shape,_corners(o.x,o.y,o.ang,L,W),o.layer*H1).astype(int),1)
    return m

def _free(m,poly_mm,h0,h1):
    q=np.zeros(m.shape,np.uint8)
    pts=np.vstack([_px(m.shape,poly_mm,h) for h in(h0,h1)]).astype(np.float32)
    if (pts<0).any() or (pts[:,0]>=m.shape[1]).any() or (pts[:,1]>=m.shape[0]).any(): return False,0.
    cv2.fillConvexPoly(q,cv2.convexHull(pts).astype(int),1); return not (m[q>0]).any(), 0.

def grips(blocks,mask):
    for b in blocks:
        m=_others(mask,b,blocks); a=np.radians(b.ang);u=np.array([np.cos(a),np.sin(a)]);v=np.array([-u[1],u[0]]); b.grips=[]
        D=cv2.distanceTransform(1-m,cv2.DIST_L2,5)/scale(1)
        for e in(1,-1):
            g=np.array([b.x,b.y])+u*e*(L/2-GRIP_IN); ok=True; clr=99.
            for sd in(1,-1):
                f=g+v*sd*(GAP/2+FT/2); poly=_corners(*f,b.ang,FW+2*MARGIN,FT+2*MARGIN)
                fr,_=_free(m,poly,(b.layer-1)*H1,b.layer*H1); ok&=fr
                p=_px(m.shape,f,b.layer*H1).round().astype(int)
                if 0<=p[0]<m.shape[1] and 0<=p[1]<m.shape[0]: clr=min(clr,float(D[p[1],p[0]]))
            if ok: b.grips.append(dict(x=float(g[0]),y=float(g[1]),end=e,clear=round(clr,1)))
        b.grips.sort(key=lambda r:-r['clear'])

# ---------------- 선 -> 도미노 자리 -----------------
def line_to_dominoes(img,px_per_mm,pitch=40.,end=15.,plate=None,smooth=1.2):
    """흰 판 위 검은 선 -> [(x,y,선 방향)] mm. 갈라진 잔가지는 무시하고 가장 긴 길만 쓴다."""
    from skimage.morphology import skeletonize
    from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import dijkstra
    from scipy.interpolate import splprep,splev
    g=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY); bg=cv2.medianBlur(cv2.resize(g,None,fx=.25,fy=.25),51); bg=cv2.resize(bg,(g.shape[1],g.shape[0]))
    m=(g.astype(int)<bg.astype(int)*.6).astype(np.uint8)
    if plate is not None: m&=plate
    m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8)); m=cv2.morphologyEx(m,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(6,6)))   # 판 이음선(가는 선)은 지움
    m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((15,15),np.uint8)); n,lab,st,_=cv2.connectedComponentsWithStats(m)
    if n<2: return [],None,{}
    m=(lab==1+st[1:,4].argmax()); sk=skeletonize(m); P=np.argwhere(sk); idx=-np.ones(sk.shape,int); idx[sk]=np.arange(len(P)); I,J,V=[],[],[]
    for dy,dx in((0,1),(1,0),(1,1),(1,-1)):
        q=P+[dy,dx]; ok=(q[:,0]<sk.shape[0])&(q[:,1]<sk.shape[1])&(q[:,1]>=0); a=np.nonzero(ok)[0]; j=idx[q[ok,0],q[ok,1]]; k=j>=0
        I+=list(a[k]);J+=list(j[k]);V+=[np.hypot(dy,dx)]*int(k.sum())
    G=coo_matrix((V,(I,J)),shape=(len(P),)*2).tocsr()
    d=dijkstra(G,False,0); a=int(np.where(np.isinf(d),-1,d).argmax()); d,pr=dijkstra(G,False,a,return_predecessors=True); b=int(np.where(np.isinf(d),-1,d).argmax()); path=[b]
    while path[-1]!=a: path.append(pr[path[-1]])
    c=np.array([img.shape[1]/2,img.shape[0]/2]); X=(P[path][:,::-1]-c)/px_per_mm; X=X[::3]
    tck,_=splprep(X.T,s=len(X)*(smooth*.5)**2); U=np.linspace(0,1,2000); C=np.array(splev(U,tck)).T; T=np.array(splev(U,tck,der=1)).T
    s=np.r_[0,np.cumsum(np.hypot(*np.diff(C,axis=0).T))]; n=int((s[-1]-2*end)//pitch)+1; S=end+((s[-1]-2*end)-(n-1)*pitch)/2+np.arange(n)*pitch
    out=[(float(np.interp(t,s,C[:,0])),float(np.interp(t,s,C[:,1])),float(np.degrees(np.interp(t,s,np.unwrap(np.arctan2(T[:,1],T[:,0])))))) for t in S]
    dth=np.gradient(np.unwrap(np.arctan2(T[:,1],T[:,0])),s); w=max(1,int(len(s)*20/s[-1])); k=np.abs(np.convolve(dth,np.ones(w)/w,'valid')).max()
    return out,C,dict(length=float(s[-1]),min_radius=float(1/max(k,1e-6)))

def stand_top(img,to_px,x0,y0,reach=20):
    """위에서 본, 서 있는 젠가의 윗면(X 15 x Y 25 mm) -> (x, y, 돌아간 각도, 또렷함) 또는 None.
    to_px: 로봇 (N,2) mm -> 사진 px. 높은 판의 가장자리라 +X 쪽 배경은 흰색이 아닐 수 있어 나머지 세 변으로 맞춘다."""
    s=4; n=int(45*s); g=np.arange(-n,n+1)/s; X,Y=np.meshgrid(x0+g,y0+g); p=to_px(np.c_[X.ravel(),Y.ravel()]).astype(np.float32).reshape(X.shape+(2,))
    c=cv2.GaussianBlur(cv2.remap(img,p[...,0],p[...,1],cv2.INTER_LINEAR),(0,0),1.2).astype(np.float32); c=c[...,2]-c[...,0]            # 나무는 빨강이 파랑보다 셈, 흰 판과 그림자는 비슷함
    E=[np.array([(sx*(7.5+o),t) for t in np.linspace(-11,11,23)]) if sx else np.array([(t,sy*(12.5+o)) for t in np.linspace(-6,6,13)]) for sx,sy in((-1,0),(0,1),(0,-1)) for o in(-1.2,1.2)]
    def score(cx,cy,a):
        u=np.array([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]]); v=[]
        for q in E:
            w=q@u; mx=((cx[:,None]+w[:,0])*s+n).astype(np.float32); my=((cy[:,None]+w[:,1])*s+n).astype(np.float32); v.append(cv2.remap(c,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).mean(1))
        d=np.stack([v[0]-v[1],v[2]-v[3],v[4]-v[5]]); return d.min(0)+.3*d.mean(0),d.min(0)
    b=(-1e9,0.,0.,0.,0.)
    for r,h,ra,ha in((reach,1.,16.,2.),(1.5,.25,2.,.5)):
        _,bx,by,ba,_=b; k=np.arange(-r,r+h/2,h); gx,gy=(z.ravel() for z in np.meshgrid(bx+k,by+k))
        for a in np.arange(ba-ra,ba+ra+ha/2,ha):
            q,m=score(gx,gy,np.radians(a)); i=int(q.argmax())
            if q[i]>b[0]: b=(float(q[i]),float(gx[i]),float(gy[i]),float(a),float(m[i]))
    return None if b[4]<8 else (x0+b[1],y0+b[2],b[3],b[4])

def wood_near(img,to_px,x,y,r=30):
    """그 자리 둘레(판 쪽)에 나무색이 젠가 윗면만큼이라도 있나"""
    g=np.arange(-r,r+1.); X,Y=np.meshgrid(x-7.5+g[g<=15],y+g); p=to_px(np.c_[X.ravel(),Y.ravel()]).astype(np.float32).reshape(X.shape+(2,)); c=cv2.remap(img,p[...,0],p[...,1],cv2.INTER_LINEAR).astype(int); return bool(((c[...,2]-c[...,0])>18).sum()>150)

def pose_fit(views,x,y,ang,h=None,sx=5.,sa=5.,seed=0):
    """기울어진 젠가 윗면 맞추기. views = [(사진, 투영함수)], 투영함수: (N,3) mm -> px.
    -> dict(x, y, ang, ha, hb, score): 윗면 가운데, 방향(도), 양 끝의 윗면 높이(판 위 mm; ha 는 ang 쪽 끝), 가장 흐린 변의 또렷함.  h 를 주면 높이는 고정"""
    rng=np.random.default_rng(seed); G=[]
    for im,f in views:
        p=f(np.array([[x,y,20.]]))[0]; r=170; x0,y0=int(max(0,p[0]-r)),int(max(0,p[1]-r)); c=im[y0:y0+2*r,x0:x0+2*r]
        g=cv2.GaussianBlur(c,(0,0),1.2).astype(np.float32); G.append((cv2.Scharr(g,-1,1,0)/16,cv2.Scharr(g,-1,0,1)/16,np.array([x0,y0]),f))
    tl=np.linspace(-.44,.44,25); tw=np.linspace(-.36,.36,11); E=[(np.c_[tl*L,np.full(25,W/2)],(1,0)),(np.c_[tl*L,np.full(25,-W/2)],(1,0)),(np.c_[np.full(11,L/2),tw*W],(0,1)),(np.c_[np.full(11,-L/2),tw*W],(0,1))]
    # 옆면이 보이는 쪽은 옆면의 아래 모서리도 함께 맞춘다 (윗면 모서리와 헷갈리지 않게)
    a0=np.radians(ang); U0=np.array([np.cos(a0),np.sin(a0)]); V0=np.array([-U0[1],U0[0]]); EV=[]
    for *_,f in G:
        e=np.array(f.eye[:2])-[x,y]; pu,pv=e@U0,e@V0; EV.append([(q,d,0.) for q,d in E]+[(E[i][0],E[i][1],-H1) for i,m in((0,pv-W/2),(1,-pv-W/2),(2,pu-L/2),(3,-pu-L/2)) if m>14])
    def score(P):
        a=np.radians(P[:,2]); u=np.stack([np.cos(a),np.sin(a)],1); v=np.stack([-u[:,1],u[:,0]],1); sn=np.clip((P[:,3]-P[:,4])/L,-.6,.6); cs=np.sqrt(1-sn**2); hm=(P[:,3]+P[:,4])/2; S=[]
        for (gx,gy,o,f),ev in zip(G,EV):
            for q,d,dn in ev:
                X=P[:,None,:2]+u[:,None]*(q[None,:,0]*cs[:,None]-dn*sn[:,None])[...,None]+v[:,None]*q[None,:,1,None]; Z=hm[:,None]+q[None,:,0]*sn[:,None]+dn*cs[:,None]; px=f(np.concatenate([X,Z[...,None]],-1).reshape(-1,3)).reshape(len(P),len(q),2)
                t=px[:,-1]-px[:,0]; t/=np.linalg.norm(t,axis=1,keepdims=True)+1e-9; m=(px-o).astype(np.float32)
                A=cv2.remap(gx,m[...,0],m[...,1],cv2.INTER_LINEAR);B=cv2.remap(gy,m[...,0],m[...,1],cv2.INTER_LINEAR); g=np.abs(-A*t[:,None,1:2]+B*t[:,None,0:1]).max(2); S.append((np.minimum(g/CAP,1)+.8*np.minimum(g/70,1)).mean(1))
        S=np.array(S); return S.mean(0)*.6+np.sort(S,0)[:2].mean(0)*.4,S.min(0)
    best=(-1.,None,0.)
    for start in ((15,15),(30,30),(32,15),(15,32)) if h is None else (h,):
        m=np.array([x,y,ang,*start],float); sd=np.array([sx,sx,sa,7.,7.])
        if h is not None: sd[3:]=0
        for it in range(9):
            P=m+rng.normal(size=(700 if it<2 else 350,5))*sd; P[0]=m
            if h is None: P[:,3:]=np.clip(P[:,3:],12,65)
            q,lo=score(P); k=q.argsort()[::-1][:35]; i=k[0]
            if q[i]>best[0]: best=(float(q[i]),P[i].copy(),float(lo[i]))
            m=P[k].mean(0); sd=np.maximum(P[k].std(0)*1.1,[.12,.12,.12,.25,.25] if h is None else [.12,.12,.12,0,0])
    P=best[1]; return dict(x=float(P[0]),y=float(P[1]),ang=float(P[2]),ha=float(P[3]),hb=float(P[4]),score=best[2],total=best[0])

# ---------------- 결과 그림 / 명령줄 -----------------
def draw(img,blocks):
    """파랑 1층, 보라 2층"""
    o=img.copy()
    for b in blocks: cv2.polylines(o,[_px(o.shape,_corners(b.x,b.y,b.ang,L,W),b.layer*H1).round().astype(int)],True,(255,90,0) if b.layer==1 else (200,0,200),3,cv2.LINE_AA)
    return o
