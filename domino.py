"""젠가를 카메라로 찾아 집고, 높은 판의 선을 따라 도미노로 세운 뒤 쓰러뜨리기.   domino_vision.py 와 real_cam.json 이 같은 폴더에 있어야 한다.
  python domino.py line       선만 찍어 도미노 자리를 보여 줌
  python domino.py line 8     선을 따라 8개까지 세우고, 물어본 뒤 쓰러뜨림. 혼자 누운 것, 겹친 것, 나란히 붙은 것 모두 됨
  python domino.py push 8     이미 서 있는 8개를 쓰러뜨리기만
  python domino.py look       젠가를 찾아 보기만 (집지 않음)
  python domino.py tilt       겹친 젠가의 기울기만 재 봄 (집지 않음)
카메라 맞춤(teach)은 real_vision.py 에 있다. 멈추고 싶으면 비상정지. 충돌 감지 설정은 건드리지 않는다."""
import sys, os, json, time
ROBOT_IP  = "192.168.3.62"
CAMERA_IP = ""                       # 비우면 로봇 주소로 먼저 해 보고, 안 되면 물어봄
FAST, SLOW = 14, 6                   # 허공 / 판 가까이에서의 속도(%)
ACC = 30                             # 가속(%). 높으면 출발하고 멈출 때 2번 관절(어깨)에 힘이 크게 걸림
EASY = .08                           # 손이 1 cm 또는 3도 움직일 때 관절이 이만큼(rad) 넘게 돌면 속도를 줄임
T_GAP, S_GAP, P_GAP = 4., 2., 0.     # 집을 때, 가장자리에 세울 때, 놓을 때 남겨 둘 틈(mm)
XO, XS, YS = -22, -116, -390         # 높은 판 바깥, 세울 자리 (판 두 장의 이음선을 피함)
LOOK = 180.                          # 사진 찍을 때 손가락 끝 높이(판 위 mm)
SURVEY = (-493., -285.)              # 흰 판 전체를 찍는 자리
MID = (-480., -300.)                 # 젠가를 들고 높이 올라가기 전에 들르는 자리 (먼 곳에서는 높이 못 올라감)
TOP = 35.                            # 서 있는 젠가를 위에서 잡는 깊이(mm). 가운데(37.5) 근처
CURVE = 35.                          # 선을 따라 세울 때 간격(mm)
# ---- 빠른 판에서 더한 숫자. 문제가 생기면 괄호 안 값(원래 값)으로 되돌린다 ----
T_OPEN, T_CLOSE = 1.0, 1.0           # 그리퍼를 열고 / 닫은 뒤 기다리는 시간(초)  (1.5, 1.5)
A_OK, E_OK = 5., 6.                  # 앞 사진과 집기 직전 사진이 이만큼(도, mm) 안에서 맞으면 더 찍지 않고 직전 사진 값으로 집음  (1.1, 1.3)
S_OK = 6.                            # 세운 젠가가 예상 자리에서 이만큼(mm) 안이면 사진 한 장으로 끝냄  (2.5)
LOW = 30.                            # 누운 젠가(두께 15)를 집을 때 판 위 이 높이부터 아래로만 천천히(mm)  (45)
LAY = 14.                            # 눕힐 때 판 위 이만큼(mm)에서 놓음. 기울기를 조금 잘못 재도 낮은 쪽 끝이 판에 먼저 닿지 않게
PUSH = 40.                           # 나란히 붙은 젠가 하나를 밀어 내는 거리(mm)
TOP_V, TOP_RUN, TOP_GO = 18, 25., 45. # 마지막에 쓰러뜨릴 때: 속도(%), 도움닫기(mm), 닿은 뒤 더 미는 거리(mm)
PUSHING = False
OPEN, CLOSE = 1, 2                   # 엔드툴 C 포트: 1 = NPN 열기, 2 = PNP 닫기
import numpy as np
D=np.pi/180; h=np.pi/2
LT=113.0                                         # 플랜지 -> 손가락 끝 (잰 값)
WHITE=np.array([[-443.1,-387.4,109.53],[-435.9,-181.9,106.78],[-773.4,-188.9,109.36],[-738.5,-370.1,106.50]])
HIGH =np.array([[-306.6,-274.9,276.07],[-110.4,-260.3,278.65],[-101.3,-618.9,278.36],[-297.4,-613.5,279.12]])
def rpy(r,p,y):
    cr,sr,cp,sp,cy,sy=np.cos(r),np.sin(r),np.cos(p),np.sin(p),np.cos(y),np.sin(y)
    return np.array([[cy*cp,cy*sp*sr-sy*cr,cy*sp*cr+sy*sr],[sy*cp,sy*sp*sr+cy*cr,sy*sp*cr-cy*sr],[-sp,cp*sr,cp*cr]])
def T(R,p): M=np.eye(4);M[:3,:3]=R;M[:3,3]=p;return M
ORG=[T(rpy(0,0,0),[0,0,77.5]),T(rpy(h,h,0),[0,-109,222]),T(np.eye(3),[-450,0,-30.5]),T(rpy(-h,0,h),[-267,0,-75]),T(rpy(h,h,0),[0,-114,83]),T(rpy(-h,0,h),[-168,0,69])]
LIM=np.array([175,175,175,175,175,215.])
def fk(q):
    M=np.eye(4);L=[]
    for i in range(6):
        c,s=np.cos(q[i]),np.sin(q[i]);M=M@ORG[i]@np.array([[c,-s,0,0],[s,c,0,0],[0,0,1,0],[0,0,0,1.]]);L.append(M)
    return M@T(np.eye(3),[0,0,60]),L
def ik(Tg,q0):
    q=q0.copy()
    for _ in range(60):
        E,L=fk(q);J=np.zeros((6,6))
        A=np.array(L);z=A[:,:3,2];r=E[:3,3]-A[:,:3,3];J[3:]=z.T;J[:3]=np.array([z[:,1]*r[:,2]-z[:,2]*r[:,1],z[:,2]*r[:,0]-z[:,0]*r[:,2],z[:,0]*r[:,1]-z[:,1]*r[:,0]])/500
        Re=Tg[:3,:3]@E[:3,:3].T;e=np.r_[(Tg[:3,3]-E[:3,3])/500,.5*np.array([Re[2,1]-Re[1,2],Re[0,2]-Re[2,0],Re[1,0]-Re[0,1]])]
        if np.abs(e).max()<1e-5: return q
        q=q+np.clip(J.T@np.linalg.solve(J@J.T+1e-6*np.eye(6),e),-.2,.2)
    return None
def euler(R): return np.degrees([np.arctan2(R[2,1],R[2,2]),np.arcsin(np.clip(-R[2,0],-1,1)),np.arctan2(R[1,0],R[0,0])])
def rot(a,t): a=a/np.linalg.norm(a);K=np.array([[0,-a[2],a[1]],[a[2],0,-a[0]],[-a[1],a[0],0]]);return np.eye(3)+np.sin(t)*K+(1-np.cos(t))*K@K
def rotvec(R):
    w=np.array([R[2,1]-R[1,2],R[0,2]-R[2,0],R[1,0]-R[0,1]])/2;s=np.linalg.norm(w);t=np.arctan2(s,(np.trace(R)-1)/2)
    if s>1e-7: return w/s*t
    if t<1: return np.zeros(3)
    S=(R+np.eye(3))/2;i=int(np.argmax(np.diag(S)));return S[:,i]/np.sqrt(S[i,i])*t
def hand(tip,yaw,pitch):
    """손가락 끝 tip, 카메라가 yaw 쪽. pitch 0 = 똑바로 아래, 90 = 눕힘(손끝이 yaw 쪽, 카메라가 위)"""
    d=np.array([np.cos(yaw*D),np.sin(yaw*D),0]);up=np.array([0,0,1.]);t=pitch*D
    a=-up*np.cos(t)+d*np.sin(t);k=d*np.cos(t)+up*np.sin(t);R=np.stack([-k,np.cross(a,-k),a],1);return T(R,np.array(tip,float)-a*LT)
def plane(P): return np.linalg.lstsq(np.c_[P[:,:2],np.ones(4)],P[:,2],rcond=None)[0]
def surf(P,x,y): return float(plane(P)@[x,y,1])-LT      # 판 윗면의 실제 높이
def near(q):
    """판과 책상까지 가장 가까운 거리(mm). 음수면 부딪힘"""
    E,L=fk(q);a,b,c,e=L[4][:3,3],L[5][:3,3],L[3][:3,3],L[2][:3,3];t=np.linspace(0,1,7)[:,None];P=[];r=[]
    for u,v,w in(([0,0,-60],[0,0,42],48),([-67,0,-60],[-67,0,0],43),([0,-25,LT-8],[0,25,LT-8],14),([0,-25,45],[0,25,45],16)): u,v=np.array(u,float),np.array(v,float);P.append((u+(v-u)*t)@E[:3,:3].T+E[:3,3]);r+=[w]*7
    t=np.linspace(0,1,12)[:,None]
    for u,v,w in((e,c,75),(c,a,65),(a,b,55)): P.append(u+(v-u)*t);r+=[w]*12
    P=np.concatenate(P);r=np.array(r);lo=HIGH[:,:2].min(0)-22;hi=HIGH[:,:2].max(0)+22;zt=HIGH[:,2].max()-LT;zd=WHITE[:,2].max()-LT
    o=np.maximum(np.maximum(lo-P[:,:2],P[:,:2]-hi),0);m=float(min((np.sqrt((o**2).sum(1)+np.maximum(P[:,2]-zt,0)**2)-r).min(),(P[:,2]-zd-r).min()))
    return m
def check(q,Tg):
    """q 에서 Tg 까지 곧게 갈 때: (끝 관절각, 가장 가까운 거리, 문제)"""
    E,_=fk(q);n=int(max(2,np.linalg.norm(Tg[:3,3]-E[:3,3])/10,np.linalg.norm(rotvec(Tg[:3,:3]@E[:3,:3].T))/D/3));w=rotvec(E[:3,:3].T@Tg[:3,:3]);m=1e9
    for t in np.linspace(0,1,n+1)[1:]:
        R=E[:3,:3]@(rot(w,np.linalg.norm(w)*t) if np.linalg.norm(w)>1e-9 else np.eye(3));q2=ik(T(R,E[:3,3]+(Tg[:3,3]-E[:3,3])*t),q)
        if q2 is None: return None,m,'닿지 않음'
        check.peak=max(check.peak,float(np.abs(q2-q).max()))
        if np.abs(q2-q).max()>.35: return None,m,'손목이 갑자기 돎(특이점)'
        if (np.abs(q2)/D>LIM-4).any(): return None,m,'관절 한계'
        q=q2;m=min(m,near(q))
    return q,m,''
check.peak=0.
def pose6(M): return [round(float(v), 3) for v in np.r_[M[:3, 3], euler(M[:3, :3])]]
def differ(p, M):
    R = rpy(*(np.array(p[3:]) * D)); return float(np.linalg.norm(np.array(p[:3]) - M[:3, 3])), float(np.linalg.norm(rotvec(M[:3, :3] @ R.T)) / D)
def trouble(r, s):
    """로봇이 스스로 멈춘 까닭"""
    if s in (8, 9): return "충돌로 멈춤"
    t = f"로봇 보호 정지 (상태 {s})" if s in (2, 15) else f"로봇 상태가 {s} 로 바뀌어 멈춤"
    try:
        v = r.get_violation_data(); t += f"\n  로봇이 알려 준 까닭: {v.get('violation_str') or '(내용 없음)'}  [코드 {v.get('violation_code')}, 관절 {v.get('j_index')}, {v.get('i_args')}, {v.get('f_args')}]"
        with open("stop_log.txt", "a", encoding="utf-8") as f: f.write(time.strftime("%m-%d %H:%M:%S ") + t + f"\n  관절 {[round(float(x), 1) for x in r.get_robot_data()['q']]}\n")
    except Exception as x: t += f"\n  까닭을 읽지 못함: {str(x)[:80]}"
    return t
def go_(r, M, SPEED):
    a = r.movel(ttarget=pose6(M), vel_ratio=SPEED, acc_ratio=ACC)
    if isinstance(a, dict) and a.get("error"): return "명령 거부: " + str(a)
    t0 = time.time(); still = None; time.sleep(.1)                # 첫 확인은 0.1초 뒤(출발하기 전에 도착으로 보지 않게), 그다음은 0.03초마다
    while time.time() - t0 < 90:
        time.sleep(.03); d = r.get_robot_data(); s = d["op_state"]
        if s not in (5, 6): why = trouble(r, s); r.stop_motion(); return why
        mm, deg = differ(d["p"], M)
        if s == 5 and mm < 1.5 and deg < 1: return ""
        still = (still or time.time()) if s == 5 else None
        if still and time.time() - still > 3: return f"도착하지 못함: {mm:.1f} mm, {deg:.1f}도 남음. 응답 {a}"
    r.stop_motion(); return "90초가 지나 멈춤"

def go(r, M, SPEED): return timed("로봇 움직임")(go_)(r, M, SPEED)
def grip(r, what):
    v = OPEN if what == "open" else CLOSE; r.set_endtool_do([{"port": "C", "states": [v]}]); time.sleep(T_OPEN if what == "open" else T_CLOSE); g = r.get_endtool_do(); s = g["signals"] if isinstance(g, dict) else g
    now = [k["states"][0] for k in s if k["port"] == "C"]
    return "" if now == [v] else f"그리퍼 신호가 안 바뀜: {g}"

import cv2, domino_vision as J
J.GAP, J.FT, J.FW, J.GRIP_IN = 35., 10., 27., 15.      # 잰 그리퍼 치수
J.FINGERS = [(500, 775), (770, 775), (865, 1024), (435, 1024)]      # 사진에서 손가락이 가리는 곳
CFG = "real_cam.json"; cfg = {}
K = np.array([-1., 0.])              # 사진 찍을 때 카메라가 있는 쪽 = 사진의 위쪽
def zh(): return max(surf(HIGH, x, y) for x in (-300, -100) for y in (-270, -610))
class Stop(Exception): pass
CLK = {}; LAP = [time.time()]
def timed(key):
    def deco(f):
        def g(*a, **k):
            t = time.time()
            try: return f(*a, **k)
            finally: CLK[key] = CLK.get(key, 0) + time.time() - t
        return g
    return deco
def lap(n):
    """젠가 하나에 걸린 시간을 나눠서 보여 주고 time_log.txt 에도 적음"""
    w = time.time() - LAP[0]; st = ", ".join(f"{k[1:]} {v:.1f}" for k, v in CLK.items() if k[0] == "@"); c = {k: CLK.get(k, 0) for k in ("로봇 움직임", "그리퍼", "사진 받기")}; m = f"{n}번째: 모두 {w:.0f}초 = " + ", ".join(f"{k} {v:.1f}" for k, v in c.items()) + f", 계산 {w - sum(c.values()):.1f} | 단계별: {st}"
    print("   [시간] " + m); CLK.clear(); LAP[0] = time.time()
    with open("time_log.txt", "a", encoding="utf-8") as f: f.write(time.strftime("%m-%d %H:%M [빠른 판] ") + m + "\n")
class Bot:
    def __init__(s):
        from neuromeka import IndyDCP3
        s.r = IndyDCP3(ROBOT_IP); s.eye = None; s.depth = TOP; s.todo = []; s.hand = None; s.nopush = False; s.pushes = 0; s.seen = 0; s.whys = []
    def q(s): return np.array(s.r.get_robot_data()["q"]) * D
    def ask(s, n): print("  ", n)
    def move(s, n, tip, yaw, pitch=0, v=FAST, lim=15, quiet=False):
        """손가락 끝 기준 이동. 가기 전에 닿는지, 판에 가까운지 검사"""
        if not quiet: s.ask(n)
        M = hand(tip, yaw, pitch); d = s.r.get_robot_data()
        if d["op_state"] in (2, 8, 9, 15): raise Stop(f"[{n}] " + trouble(s.r, d["op_state"]))
        if d["op_state"] != 5: raise Stop(f"로봇 상태가 {d['op_state']} 입니다 (5 = 대기)")
        check.peak = 0.; _, m, e = check(np.array(d["q"]) * D, M)
        if e or m < lim: raise Stop(f"[{n}] 움직이기 전에 멈춤: " + (e or f"판에 너무 가까움 {m:.0f} mm"))
        if check.peak > EASY: v = max(3, int(v * EASY / check.peak))              # 관절이 빨리 돌아야 하는 길은 그만큼 천천히
        e = go(s.r, M, v)
        if e: raise Stop(f"[{n or '이동'}] {e}")
    def grip(s, what, quiet=False):
        if what == "open" and s.hand == "open": return            # 이번 실행에서 이미 열어 둔 상태면 또 열지 않음
        if not quiet: s.ask("그리퍼 " + ("열기" if what == "open" else "닫기"))
        s.hand = None; e = timed("그리퍼")(grip)(s.r, what)
        if e: raise Stop(e)
        s.hand = what
    @timed("사진 받기")
    def photo(s, name):
        t0 = time.time()
        if s.eye is None:
            from neuromeka import IndyEye
            for ip in [CAMERA_IP or cfg.get("camera") or ROBOT_IP, None, None]:
                ip = ip or input("카메라(IndyEye) 주소: ").strip()
                try: s.eye = IndyEye(ip); s.eye.image(); cfg["camera"] = ip; break
                except Exception as e: s.eye = None; print(f"   {ip} 에서 사진을 못 받음: {str(e)[:80]}")
            if s.eye is None: raise Stop("카메라에 연결하지 못했습니다")
        s.eye.image(); time.sleep(max(0., .4 - (time.time() - t0)))      # 버릴 첫 장을 받는 동안 흔들림도 가라앉음 (멈춘 뒤 0.4초는 그대로 지킴)
        for _ in range(2): im = s.eye.image()                    # 한 장 전 사진이 먼저 오므로 모두 합해 세 번째 것
        im = np.array(im.convert("RGB"))[..., ::-1].copy(); os.makedirs("photos", exist_ok=True)
        if im.shape[:2] != (1024, 1280): im = cv2.resize(im, (1280, 1024))
        cv2.imwrite(f"photos/{name}.png", im); return im
def ready(b):
    d = b.r.get_robot_data(); M = T(rpy(*(np.array(d["p"][3:]) * D)), np.array(d["p"][:3])); mm, deg = differ(d["p"], fk(np.array(d["q"]) * D)[0])
    if d["op_state"] != 5: raise Stop(f"로봇 상태가 {d['op_state']} 입니다. 직접교시를 끄거나 콘티에서 복구하세요")
    if mm > 15 or deg > 3: raise Stop(f"계산과 실제 위치가 {mm:.0f} mm, {deg:.0f}도 다릅니다. 콘티의 툴 프레임을 확인하세요")
    return M
def rise(b):
    """지금 자리에서 곧게 위로 올라간 뒤 똑바로 아래로"""
    M = ready(b); z = (surf(WHITE, -600, -285) + LOOK if M[0, 3] < -420 else zh() + 120) + LT
    if M[2, 3] < z - 5:
        b.ask("곧게 위로 올라가기"); U = M.copy(); U[2, 3] = z; _, m, e = check(b.q(), U)
        if e: raise Stop("위로 못 올라감: " + e)
        e = go(b.r, U, SLOW)
        if e: raise Stop(e)
def angdiff(a, b): return (a - b + 180) % 360 - 180
def turn(b, xy, z, y1):
    """제자리에서 손목 돌리기. 90도씩 나눠 관절 한계에 안 걸리는 쪽으로"""
    M = ready(b); k = -M[:3, 0]; y0 = float(np.degrees(np.arctan2(k[1], k[0]))); dy = angdiff(y1, y0)
    home = abs(angdiff(y1, 180)) < 1                               # 180도로 돌아올 때는 손목이 늘 같은 쪽으로 감기게 (6번 관절이 음수)
    if abs(dy) < .5 and not (home and b.q()[5] > 0): return
    for d in sorted((dy, dy - 360, dy + 360), key=abs):
        q = b.q(); n = max(1, int(np.ceil(abs(d) / 60))); path = [y0 + d * (i + 1) / n for i in range(n)]; ok = True
        for y in path:
            q, m, e = check(q, hand((*xy, z), y, 0))
            if e or m < 15: ok = False; break
        if ok and not (home and q[5] > 0):
            for y in path: b.move("손목 돌리기", (*xy, z), y, quiet=True)
            return
    raise Stop("손목을 그 방향으로 돌릴 수 없음")

def travel(b, n, xy, z, y1, home=False, down=None):
    """옮기기와 손목 돌리기를 한 번에 (손은 똑바로 아래). 원래의 옮기기 -> 멈춤 -> 돌리기를 합친 것.
    출발 전에 길 전체를 검사한다: 닿는지, 관절 한계, 판과의 거리, 높은 판 위에서는 서 있는 도미노보다 충분히 높은지. 하나라도 안 되면 움직이지 않고 False.
    y1 에 방향을 둘 주면 덜 도는 쪽을 고름. down 은 도착한 뒤 내려갈 높이(거기까지 닿는지 미리 봄). 성공하면 그 손목 방향을 돌려줌"""
    M = ready(b); k = -M[:3, 0]; y0 = float(np.degrees(np.arctan2(k[1], k[0]))); p0 = M[:3, 3] + M[:3, 2] * LT; p1 = np.array([*xy, z], float)
    if M[2, 2] > -.999: return False                               # 손이 기울어 있으면 쓰지 않음
    top = zh() + (90 if b.hand == "open" else 140); lo = HIGH[:, :2].min(0) - 40; hi = HIGH[:, :2].max(0) + 40      # 서 있는 도미노 75 + 여유 15, 들고 있으면 아래로 나온 만큼 더
    edge = np.array([-380., np.clip((p0[1] + p1[1]) / 2, -420, -250), max(p0[2], p1[2])])                          # 곧바로 가면 낮을 때: 높은 판을 벗어날 때까지 높이를 지키는 길
    for pts in ([p0, p1], [p0, edge, p1]):
        w = np.array([pts[i] + (pts[i + 1] - pts[i]) * f for i in range(len(pts) - 1) for f in np.linspace(0, 1, 40)])
        if ((w[:, :2] > lo).all(1) & (w[:, :2] < hi).all(1) & (w[:, 2] < top)).any(): continue
        for d in sorted((angdiff(y, y0) + t for y in np.atleast_1d(y1) for t in (0, -360, 360)), key=abs):
            q = b.q(); m = max(len(pts) - 1, int(np.ceil(abs(d) / 100))); ok = True
            path = list(pts[1:-1]); path += [pts[-2] + (p1 - pts[-2]) * (i + 1) / (m - len(path)) for i in range(m - len(path))]; path = [(p, y0 + d * (i + 1) / m) for i, p in enumerate(path)]
            for p, y in path:
                q, c, e = check(q, hand(p, y, 0))
                if e or c < 15: ok = False; break
            if ok and down is not None: ok = not check(q, hand((*xy, down), y0 + d, 0))[2]
            if ok and not (home and q[5] > 0):
                b.ask(n)
                for p, y in path: b.move(n, p, y, quiet=True)
                return angdiff(y0 + d, 0) or 360.
    return False

# ---------------- 카메라 <-> 로봇 ----------------
def look(b, xy, name): b.move("사진 찍는 자리로", (*xy, surf(WHITE, *xy) + LOOK), 180); return b.photo(name)
def set_scale(s1): J.CAM_H = LOOK + cfg["lt"]; J.F_PX = s1 * (J.CAM_H - 15)
def to_robot(tool, p): return np.array(tool) + np.linalg.solve(np.array(cfg["M"]), np.array(p) - np.array(cfg["C"]))
def to_photo(tool, p): return np.array(cfg["C"]) + np.array(cfg["M"]) @ (np.array(p) - np.array(tool))
def ang_robot(deg): u = np.linalg.solve(np.array(cfg["M"]), [np.cos(deg * D), np.sin(deg * D)]); return float(np.degrees(np.arctan2(u[1], u[0])))


def carry(b, xy, yaw):
    """들고 있는 젠가를 가장자리에 세우고 위에서 다시 잡아 들어 올림"""
    H = zh() + 200; zs = surf(HIGH, XS, YS)
    if not travel(b, "높이 올라가며 손목 되돌리기", MID, H, 180, home=True):         # 한 번에 못 가면 원래 순서대로
        h0 = surf(WHITE, *MID) + LOOK; b.move("위로", (*xy, surf(WHITE, *xy) + LOOK), yaw); b.move("로봇 가까이로", (*MID, h0), yaw); turn(b, MID, h0, 180); b.move("높이 올라가기", (*MID, H), 180)
    b.move("높은 판 바깥쪽으로 가며 45도 눕히기", (XO, YS, H), 180, 45); b.move("내려가며 90도 눕히기", (XO, YS, zs + 110), 180, 90)
    g = 60 + S_GAP; b.move("세울 자리 바로 위로", (XS, YS, zs + g + 18), 180, 90); b.move("천천히 내려가 세우기", (XS, YS, zs + g), 180, 90, SLOW, -5)
    b.grip("open"); b.move("손가락이 빠질 때까지 천천히 뒤로", (XS + 35, YS, zs + g), 180, 90, SLOW, -5); b.move("올라가며 반만 세우기", (max(XO, XS + 80), YS, zs + 150), 180, 45)
    xc, yc, yaw2, depth = see_standing(b, XS - T_GAP + 7.5, YS, zs); b.depth = depth
    b.move("서 있는 젠가 바로 위로", (xc, yc, zs + 88), yaw2)
    b.move("가운데까지 천천히" if depth == TOP else "얕게 내려가기", (xc, yc, zs + 75 - depth), yaw2, 0, SLOW); b.grip("close"); b.move("바닥에서 천천히 떼기", (xc, yc, zs + 75 - depth + 20), yaw2, 0, SLOW); b.move("위로", (xc, yc, zs + 185), yaw2)
def see_standing(b, x, y, zs):
    """세워 둔 젠가를 위에서 찍어 진짜 자리와 각도를 구함 -> (잡을 X, Y, 손목 방향, 깊이).
    젠가 윗면까지의 거리를 카메라를 맞출 때와 똑같이 해서(손끝이 윗면 위 LOOK-15) 그때의 맞춤을 그대로 쓴다"""
    k = J.scale(1); C = np.array(cfg["C"]); M = np.array(cfg["M"]); x0, y0 = x, y; b.seen += 1
    for n in range(1, 4):
        t = np.array([x + 77, y]); b.move(f"세운 젠가 찍기 {n}", (*t, zs + 75 + LOOK - 15), 180); im = b.photo(f"stand_{b.seen}_{n}")      # 카메라를 젠가 바로 위에
        f = lambda p: (C + (np.asarray(p) - t) @ M.T) * k + [640, 512]; r = J.stand_top(im, f, x, y)
        if r is None: break
        cx, cy, a, sc = r; o = im.copy(); w = np.radians(a); c = np.array([[np.cos(w), np.sin(w)], [-np.sin(w), np.cos(w)]])
        cv2.polylines(o, [f([cx, cy] + np.array([(-7.5, -12.5), (7.5, -12.5), (7.5, 12.5), (-7.5, 12.5)]) @ c).round().astype(int)], True, (0, 160, 0), 2, cv2.LINE_AA); cv2.imwrite(f"photos/stand_{b.seen}_found.png", o)
        e = float(np.hypot(cx - x, cy - y)); x, y = cx, cy
        if abs(x - x0) > 25 or abs(y - y0) > 18: r = None; break
        if e < S_OK: print(f"   세운 젠가: 예상보다 X {x - x0:+.1f}, Y {y - y0:+.1f} mm, {a:+.1f}도 -> 여기에 맞춰 가운데를 잡음"); return x + cfg.get("sx", 0.), y + cfg.get("sy", 0.), 180 + a, TOP
    if r is None and not J.wood_near(im, f, x0, y0): raise Stop(f"세워 둔 젠가가 안 보임. 쓰러졌는지 보세요. photos/stand_{b.seen}_{n}.png")
    print("   세운 젠가를 또렷이 못 찾음 -> 예전처럼 위쪽 12 mm 만 얕게 잡음"); return x0, y0, 180., 12.
def rest(b):
    """제자리에서 손목을 처음 방향(카메라가 높은 판 반대쪽)으로"""
    M = ready(b); turn(b, (M[:3, 3] + M[:3, 2] * LT)[:2], M[2, 3] - LT, 180)
def place(b, i, spot):
    x, y, a = spot; z = surf(HIGH, x, y); up = z + 185
    w = travel(b, f"{i + 1}번째 자리 위로", (x, y), up, (a, a + 180), down=z + 75 - b.depth)          # 180도 돌려 놓아도 같은 모양
    if w: a = w
    else: rest(b); b.move(f"{i + 1}번째 자리 위로", (x, y, up), 180); turn(b, (x, y), up, a)
    b.move("젠가 내리기", (x, y, z + 75 - b.depth + 15), a); b.move("젠가를 내려놓기", (x, y, z + 75 - b.depth + P_GAP), a, 0, SLOW); b.grip("open"); b.move("천천히 위로 빠지기", (x, y, z + 85), a, 0, SLOW); b.move("위로", (x, y, zh() + 200), a)
LINE_LOOK = (-143., -440.)
def can_place(b, x, y, a):
    z = surf(HIGH, x, y); q0, m, e = check(b.q(), hand((x, y, z + 185), 180, 0))
    if e: return False
    for d in sorted((angdiff(a, 180), angdiff(a, 180) - 360, angdiff(a, 180) + 360), key=abs):
        q, n, e = q0, max(1, int(np.ceil(abs(d) / 60))), ""
        for i in range(n):
            if not e: q, m, e = check(q, hand((x, y, z + 185), 180 + d * (i + 1) / n, 0))
        if not e: q, m, e = check(q, hand((x, y, z + 75 - TOP), a, 0))
        if not e: return True
    return False
def read_line(b):
    """빈 높은 판을 찍어 선 -> [(x, y, 방향)]. 로봇에서 먼 쪽 끝부터"""
    b.move("높은 판 위로", (*LINE_LOOK, zh() + 185), 180); im = b.photo("line"); k = J.F_PX / J.CAM_H; mid = HIGH[:, :2].mean(0)
    Q = np.array([(np.array(cfg["C"]) + np.array(cfg["M"]) @ (p + 5 * np.sign(p - mid) - np.array(LINE_LOOK))) * k + [640, 512] for p in HIGH[:, :2]]); pl = np.zeros(im.shape[:2], np.uint8); cv2.fillConvexPoly(pl, cv2.convexHull(Q.astype(np.float32)).round().astype(int), 1); cv2.fillPoly(pl, [np.array(J.FINGERS, np.int32)], 0)      # 잰 네 모서리 안에서만 선을 찾음
    P, C, info = J.line_to_dominoes(im, k, CURVE, plate=pl, end=12.)
    if len(P) < 3: raise Stop("선을 못 찾음. photos/line.png 를 보내 주세요")
    S = []
    for x, y, t in P: w = to_robot(LINE_LOOK, (x, y)); S.append((float(w[0]), float(w[1]), ang_robot(t) % 180))
    o = im.copy(); order = range(len(S)) if S[0][1] < S[-1][1] else range(len(S) - 1, -1, -1); bad = []
    for n, j in enumerate(order, 1):
        x, y, a = S[j]; why = "세우는 자리와 너무 가까움" if x > -165 and abs(y - YS) < 85 else "판 가장자리" if not (HIGH[:, 0].min() - 5 < x < HIGH[:, 0].max() + 5 and HIGH[:, 1].min() - 5 < y < HIGH[:, 1].max() + 5) else "" if can_place(b, x, y, a) else "" if can_place(b, x, y, a + 180) else "팔이 안 닿음"
        if not why and not can_place(b, x, y, a): S[j] = (x, y, a + 180)
        if why: bad.append(f"{n}번: {why}")
        q = (J._corners(P[j][0], P[j][1], P[j][2], 15, 25) * k + [640, 512]).round().astype(int); cv2.polylines(o, [q], True, (0, 0, 255) if why else (0, 160, 0), 3, cv2.LINE_AA); cv2.putText(o, str(n), tuple(int(v) for v in q.max(0) + 4), 0, .8, (200, 0, 0), 2)
    cv2.imwrite("photos/line_plan.png", o); S = [S[j] for j in order]
    print(f"\n  선 길이 {info['length']:.0f} mm, 도미노 자리 {len(S)}곳, 가장 급하게 굽은 곳 반지름 {info['min_radius']:.0f} mm\n  그림: photos/line_plan.png")
    try: os.startfile(os.path.abspath("photos/line_plan.png"))
    except Exception: pass
    if info["min_radius"] < 80: print("  !! 굽은 곳이 급합니다(80 mm 미만). 여기서 끊길 수 있으니 더 완만하게 다시 긋는 것이 좋습니다")
    if bad: raise Stop("세울 수 없는 자리가 있음: " + ", ".join(bad) + ". 그림의 빨간 자리를 피해 다시 그어 주세요")
    json.dump(S, open("real_line.json", "w")); return S
def pick_at(b, p, yaw):
    zw = surf(WHITE, *p); b.grip("open"); b.move("젠가 바로 위로", (*p, zw + LOW), yaw); b.move("잡을 높이까지 천천히", (*p, zw + T_GAP), yaw, 0, SLOW, -15)
    b.grip("close"); b.move("천천히 들어 올리기", (*p, zw + LOW), yaw, 0, SLOW, -15)


def push_plan(b):
    """나란히 붙어 7.5 x 5 cm 로 보이는 두 젠가 -> 한 개의 짧은 변(2.5 cm)만 손가락 하나로 밀 길 (손의 출발, 도착, 손목 방향). 없으면 None.
    그리퍼는 연 채로 쓴다: 한 손가락(두께 10)이 밀고 다른 손가락은 바깥쪽 빈 곳을 지나감"""
    bl, mk = J.detect(b.im); P = [(to_robot(SURVEY, (q.x, q.y)), ang_robot(q.ang)) for q in on_white(bl)]; k1 = J.scale(1); can = []
    px = lambda c, a, l, w: (np.array([to_photo(SURVEY, z) for z in J._corners(*c, a, l, w)]) * k1 + [640, 512]).round().astype(int); W4 = cv2.convexHull(WHITE[:, :2].astype(np.float32))
    for i, (c, a) in enumerate(P):
        u = np.array([np.cos(a * D), np.sin(a * D)]); v = np.array([-u[1], u[0]])
        for j, (c2, a2) in enumerate(P):
            r = c2 - c
            if i == j or abs((a2 - a + 90) % 180 - 90) > 8 or not 19 < abs(r @ v) < 32 or abs(r @ u) > 26: continue
            n = -v * np.sign(r @ v); m = mk.copy(); cv2.fillConvexPoly(m, px(c, a, 82, 32), 0); cv2.fillConvexPoly(m, px(c2, a2, 82, 32), 0)
            def free(cc, l, w):
                z = np.zeros_like(m); cv2.fillConvexPoly(z, px(cc, a, l, w), 1); return z.any() and not (m[z > 0] > 0).any()
            for e in (1, -1):
                s = u * e; st = c + n * 24.5 - s * 61; en = st + s * (10 + PUSH); lead = c + s * (37.5 + PUSH)
                if not all(cv2.pointPolygonTest(W4, tuple(map(float, q)), True) > 3 for q in (lead + v * 13, lead - v * 13)): continue      # 판 밖으로 밀리면 안 됨
                if not (free(c - s * 60 + n * 2, 42, 16) and free((st + en) / 2 + n * 22.5, 34 + 10 + PUSH, 17) and free(c + s * (37.5 + PUSH / 2 + 2), PUSH + 2, 29)): continue
                for y in (np.degrees(np.arctan2(s[1], s[0])), np.degrees(np.arctan2(-s[1], -s[0]))):
                    if hits_board(st, y) or hits_board(en, y): continue
                    for d in (angdiff(y, 180), angdiff(y, 180) - 360 * np.sign(angdiff(y, 180))):
                        z = surf(WHITE, *st); g, w, x = check(b.q(), hand((*st, z + LOOK), 180, 0)); t = int(np.ceil(abs(d) / 60)) or 1
                        for f in range(t):
                            if not x: g, w, x = check(g, hand((*st, z + LOOK), 180 + d * (f + 1) / t, 0))
                        if not x: g, w, x = check(g, hand((*st, z + T_GAP), y, 0))
                        if not x and w > -15: g, w, x = check(g, hand((*en, z + T_GAP), y, 0))
                        if not x and w > -15: can.append((abs(d), i, st, en, angdiff(y, 0)))
    return min(can, key=lambda q: q[:2])[2:] if can else None
def push_apart(b):
    """붙은 두 개를 밀어서 어긋나게 함. 했으면 True"""
    global PUSHING
    if b.nopush or b.pushes >= 8: return False
    rest(b); p = push_plan(b)
    if p is None: return False
    b.pushes += 1; st, en, y = p; z = surf(WHITE, *st); print("   나란히 붙은 젠가를 찾음 -> 하나의 짧은 변을 밀어서 뗌"); b.grip("open")
    if not travel(b, "밀 자리 위로", st, z + LOOK, y): b.move("밀 자리 위로", (*st, z + LOOK), 180); turn(b, st, z + LOOK, y)
    b.move("젠가 끝 뒤로 내려가기", (*st, z + LOW), y); b.move("바닥 가까이", (*st, z + T_GAP), y, 0, SLOW, -15); PUSHING = True
    try: b.move(f"천천히 {PUSH:.0f} mm 밀기", (*en, surf(WHITE, *en) + T_GAP), y, 0, SLOW, -15)
    finally: PUSHING = False
    back = en - (en - st) / np.linalg.norm(en - st) * 5; b.move("조금 물러나기", (*back, surf(WHITE, *back) + T_GAP), y, 0, SLOW, -15); b.move("위로", (*back, z + LOW + 10), y, 0, SLOW, -15); b.move("위로", (*back, z + LOOK), y); b.todo = []; return True
def topple(b, S, N):
    """세운 도미노의 끝을 옆 도미노 쪽으로 밀어 쓰러뜨림. 1번이 안 닿으면 마지막 것을 밂. 앞 손가락의 2.7 cm 폭 바깥 면으로 윗부분을 밂"""
    global PUSHING
    why = ""
    for i, j in ((0, 1), (N - 1, N - 2)):
        x, y, a = S[i]; f = np.array([np.cos(a * D), np.sin(a * D)]); f = f * np.sign(f @ (np.array(S[j][:2]) - [x, y])); c = np.array([x, y]); st = c - f * (7.5 + 27.5 + TOP_RUN); en = c - f * (7.5 + 27.5 - TOP_GO); zt = surf(HIGH, x, y) + 48; H = zh() + 200; dr = float(np.degrees(np.arctan2(f[1], f[0])))
        if any(np.hypot(*(np.array(q[:2]) - st)) < 45 for q in S[:N]): why = "뒤에 다른 도미노가 있음"; continue
        for y1 in sorted((angdiff(dr + 90, 0), angdiff(dr - 90, 0)), key=lambda q: abs(angdiff(q, 180))):
            g, m, e = check(b.q(), hand((*st, H), 180, 0)); t = angdiff(y1, 180); ok = False
            for d in (t, t - 360 * np.sign(t)):
                g2, e2 = g, e
                for q in range(3):
                    if not e2: g2, _, e2 = check(g2, hand((*st, H), 180 + d * (q + 1) / 3, 0))
                if not e2: g2, _, e2 = check(g2, hand((*st, zt), y1, 0))
                if not e2: g2, _, e2 = check(g2, hand((*en, zt), y1, 0))
                ok |= not e2
            if not ok: why = "팔이 안 닿음"; continue
            try:
                b.grip("open")
                if not travel(b, f"{i + 1}번 도미노 뒤쪽 위로", st, H, y1): rest(b); b.move(f"{i + 1}번 도미노 뒤쪽 위로", (*st, H), 180); turn(b, st, H, y1)
                b.move("도미노 뒤로 내려가기", (*st, zt), y1)
            except Stop as x:
                if not any(w in str(x) for w in ("닿지", "관절", "돌릴 수")): raise
                why = "팔이 안 닿음"; continue
            PUSHING = True
            try: b.move(f"{i + 1}번을 밀어 쓰러뜨리기", (*en, zt), y1, 0, TOP_V)
            finally: PUSHING = False
            b.move("위로", (*en, H), y1); rest(b); print("\n쓰러뜨렸습니다."); return
    raise Stop("쓰러뜨릴 수 없음: " + why + ". 1번 도미노를 손으로 밀어 주세요")
def finish(b, S, N):
    if N < 2: return
    if input("\n  촬영 준비가 됐고, 비상정지에 손이 있고, 팔 범위에 사람이 없으면 yes. 끝 도미노를 밀어 쓰러뜨립니다 (안 하려면 Enter): ").strip().lower() == "yes": topple(b, S, N)
    else: print(f"  나중에 쓰러뜨리려면  python domino.py push {N}")
def wrist(b, c, a, k):
    """자리 c, 각도 a 인 젠가를 집을 손목 방향. 팔이 닿고 높은 판에 안 부딪히는 것만, 덜 도는 것부터 -> (방향, 도는 양). 없으면 None"""
    can = []
    for y in (a, a + 180):
        u = np.array([np.cos(y * D), np.sin(y * D)]); p = c + u * 22.5; y = angdiff(y, 0); dy = angdiff(y, 180)
        if not (k["one"] and u @ k["side"] < 0) and not hits_board(p, y): can += [(d, y, p) for d in (dy, dy - 360 * np.sign(dy))]
    for d, y, p in sorted(can, key=lambda v: abs(v[0])):              # 손목이 실제로 도는 양이 적은 것부터. 관절 한계 때문에 멀리 돌아가야 하는 쪽은 뒤로 밀림
        zw = surf(WHITE, *p); j, m, e = check(b.q0, hand((*p, zw + LOOK), 180, 0)); n = int(np.ceil(abs(d) / 60)) or 1
        for i in range(n):
            if not e: j, m, e = check(j, hand((*p, zw + LOOK), 180 + d * (i + 1) / n, 0))
        if not e: j, m, e = check(j, hand((*p, zw + T_GAP), y, 0))
        if not e and m > -15: return y, abs(d)
    return None
def closer(b, c, name):
    """원래 하던 가까운 사진. 바로 맞추기가 안 될 때만 씀 -> (자리, 각도) 또는 None"""
    t = c - K * 35; H = surf(WHITE, *t) + LOOK
    if not travel(b, "가까이에서 다시 찍기", t, H, 180, home=True): rest(b); b.move("가까이에서 다시 찍기", (*t, H), 180)
    b2, _ = J.detect(b.photo(name + "_close"), near=(*to_photo(t, c), 25)); w = [(to_robot(t, (k.x, k.y)), k) for k in b2]; w = [k for k in w if np.hypot(*(k[0] - c)) < 12]
    if not w: return None
    c2, k = min(w, key=lambda k: np.hypot(*(k[0] - c))); return c2, ang_robot(k.ang)
def on_white(bl):
    """흰 판 위에 있는 것만"""
    lo, hi = WHITE[:, :2].min(0) - 15, WHITE[:, :2].max(0) + 15
    return [q for q in bl if (lambda w: (w > lo).all() and (w < hi).all())(to_robot(SURVEY, (q.x, q.y)))]
def touching(mk, q):
    """다른 젠가와 닿거나 겹쳐 있나"""
    hull = lambda l, w: cv2.convexHull(np.vstack([J._px(mk.shape, J._corners(q.x, q.y, q.ang, l, w), h_) for h_ in (0, 15)]).astype(np.float32)).round().astype(int)
    z = np.zeros_like(mk); cv2.fillConvexPoly(z, hull(87, 37), 1); cv2.fillConvexPoly(z, hull(81, 31), 0); return int((mk[z > 0] > 0).sum()) > 25
def survey(b, name):
    """전체 사진. 혼자 떨어져 누운 젠가(좋은 것부터)를 b.todo 에 기억"""
    t = (*SURVEY, surf(WHITE, *SURVEY) + LOOK)
    if not travel(b, "사진 찍는 자리로", t[:2], t[2], 180, home=True): rest(b); b.move("사진 찍는 자리로", t, 180)
    b.im = b.photo(name); b.q0 = b.q(); bl, b.mk = J.detect(b.im); bl = on_white(bl); J.grips(bl, b.mk); b.todo = []; b.picked = 0; alone = [q for q in bl if not touching(b.mk, q)]
    cv2.imwrite(f"photos/{name}_found.png", J.draw(b.im, bl)); print(f"   젠가 {len(bl)}개 찾음, 그중 혼자 떨어진 것 {len(alone)}개  (그림: photos/{name}_found.png)")
    for q in sorted([q for q in alone if q.grips], key=lambda q: -q.score - .01 * min(q.grips[0]["clear"], 30)):
        c = to_robot(SURVEY, (q.x, q.y)); b.todo.append(dict(c=c, a=ang_robot(q.ang), one=len(q.grips) == 1, side=to_robot(SURVEY, (q.grips[0]["x"], q.grips[0]["y"])) - c))
def get(b, name):
    """젠가 하나를 똑바로 잡은 상태로 만듦 -> (잡은 자리, 손목 방향).  혼자 누운 것 -> 겹친 것(눕혔다 다시 잡기) -> 나란히 붙은 것(밀어서 떼기) 순서"""
    old = bool(b.todo)
    if not old: survey(b, name)
    while b.todo:
        k = b.todo.pop(0); c = k["c"]; w = wrist(b, c, k["a"], k)
        if w is None: continue
        y, d = w
        if d > 180 and not k.get("late") and (b.todo or b.picked): k["late"] = True; b.todo.append(k); continue      # 손목을 반 바퀴 넘게 돌려야 하는 것은 뒤로
        if k.get("late") and b.picked: b.todo = []; return get(b, name)
        print(f"   고른 젠가: X {c[0]:.0f}  Y {c[1]:.0f}  방향 {y:.0f}도")
        try:
            r = align(b, c, y, name)
            if r is None:                                          # 놓치면 가까이에서 한 장 더
                w = closer(b, c, name); v = w and wrist(b, *w, k); r = v and align(b, w[0], v[0], name)
                if not r: rest(b); continue
        except Stop as x:
            if not unreachable(x): raise
            rest(b); print("   닿기 어려운 자리라 다른 젠가를 고름"); continue
        c, y = r; p = c + unit(y) * 22.5; b.picked += 1; pick_at(b, p, y); return p, y
    if old: return get(b, name)                                    # 기억해 둔 것을 다 썼으니 새로 찍음
    g = tilted(b, name)
    if g is None:
        if push_apart(b): return get(b, name)
        raise Stop("집을 수 있는 젠가가 없음. " + (" / ".join(b.whys) or "흰 판에 젠가를 더 놓아 주세요"))
    if b.flat: pick_at(b, g[0], g[2]); return g[0], g[2]
    pick_tilted(b, *g); return lay_flat(b, name)
def unit(y): return np.array([np.cos(y * D), np.sin(y * D)])
def unreachable(x): return any(w in str(x) for w in ("닿지", "관절", "돌릴 수", "특이점"))
def tilted(b, name):
    """겹친 젠가 중 윗면이 다 보이는 것을 두 자리에서 찍어 기울기를 재고 잡을 곳을 고름 -> (잡을 윗면 점, 판 위 높이, 손목 방향, 기울기) 또는 None"""
    rest(b); b.whys = []; b.free = 0; later = []; bl = [q for q in on_white(J.detect(b.im, layers=(1, 2))[0]) if min(q.sides) > .05]
    for n, q in enumerate(sorted(bl, key=lambda q: (-q.layer, -q.score)), 1):
        r = measure(b, name, n, q, bl)
        if r is None: continue
        if r["under"]: later.append(r); continue                   # 다른 젠가 밑에 있을 수 있는 것은 맨 나중에
        g = choose(b, name, r)
        if g is not None: return g
    if later and not b.nopush and push_apart(b): survey(b, name); return tilted(b, name)
    for r in later:
        g = choose(b, name, r)
        if g is not None: return g
    return None
def measure(b, name, n, q, bl):
    """두 자리에서 찍어 자세를 재고, 손가락이 들어갈 수 있는 자리들을 구함"""
    c = to_robot(SURVEY, (q.x, q.y)); a = ang_robot(q.ang); v = unit(a + 90); ts = [c - K * 45 + v * 45, c - K * 45 - v * 45]
    if any(check(b.q(), hand((*t, surf(WHITE, *t) + LOOK), 180, 0))[2] for t in ts): b.whys.append(f"{n}번: 로봇에서 너무 멂"); return None
    now = ready(b)[:2, 3]; ts.sort(key=lambda t: np.hypot(*(t - now))); vs = [(look(b, t, f"{name}_{n}{s}"), view(t)) for t, s in zip(ts, "ab")]
    p = J.pose_fit(vs, *c, a); draw_pose(*vs[0], p, f"{name}_{n}_pose"); tilt = float(np.degrees(np.arcsin(np.clip((p["ha"] - p["hb"]) / 75, -1, 1)))); me = np.array([p["x"], p["y"]]); hm = (p["ha"] + p["hb"]) / 2
    print(f"   {n}번 후보 X {me[0]:.0f} Y {me[1]:.0f}: 양 끝 높이 {p['ha']:.0f}, {p['hb']:.0f} mm, 기울기 {abs(tilt):.0f}도")
    if p["score"] < .42 or abs(tilt) > 28 or np.hypot(*(me - c)) > 14: b.whys.append(f"{n}번: 기울기를 재지 못함"); return None
    wood = J.block_mask(vs[0][0], J.plate_mask(vs[0][0])); u = unit(p["ang"]); w = unit(p["ang"] + 90); s, co = np.sin(tilt * D), np.cos(tilt * D); f = vs[0][1]
    paint = lambda m, P, val: cv2.fillConvexPoly(m, cv2.convexHull(f(np.array(P, float)).astype(np.float32)).round().astype(int), val)
    paint(wood, [[*(me + u * e * 39.5 * co + w * g * 14.5), max(hm + e * 37.5 * s - d, 0)] for e in (1, -1) for g in (1, -1) for d in (-1, 16)], 0)      # 자기 자신은 지움
    ring = np.zeros_like(wood); paint(ring, [[*(me + u * e * 42.5 * co + w * g * 17.5), hm] for e in (1, -1) for g in (1, -1)], 1)
    low = hm < 20 and abs(tilt) < 6; touch = (wood[ring > 0] > 0).sum() > 25
    if low and touch and beside(vs, wood, ring, me, q, bl): touch = False                  # 바닥에 나란히 붙어 있기만 함
    flat = abs(tilt) < 3 and hm < 19 and not touch; opt = []
    for e, off in ((1, 22.5), (-1, 22.5), (1, 12.), (-1, 12.), (1, 0.)):                   # 끝이 막혔으면 가운데 쪽도 (눕혔다 다시 잡으므로)
        th = tilt * e; k = u * e; hg = hm + off * np.sin(th * D); g = me + k * off * co; tip = hg - 11 * np.cos(th * D); ok = tip >= 2.5
        for sd in (1, -1):
            if not ok: break
            ft = J._corners(*(g + w * sd * 22.5), p["ang"], 31, 14); m = np.zeros_like(wood); paint(m, np.c_[ft, np.full(4, min(tip, 15.))], 1); part = (wood[m > 0] > 0).mean() if m.any() else 1
            if any(o is not q and o.layer >= 2 and cv2.intersectConvexConvex(ft.astype(np.float32), J._corners(*to_robot(SURVEY, (o.x, o.y)), ang_robot(o.ang), 75, 25).astype(np.float32))[0] > 0 for o in bl): ok = False
            elif part > .02: ok = tip >= 17 and below(vs, wood, ft, tip)                    # 나무가 있으면 손끝보다 확실히 낮을 때만
        if ok: y = angdiff(p["ang"] + (0 if e > 0 else 180), 0); opt.append((0 if flat else round(-hg / 4), -off, abs(angdiff(y, 180)), y, off, hg, th))
    if not opt: b.whys.append(f"{n}번: 양옆에 손가락이 들어갈 틈이 없음"); return None
    return dict(n=n, p=p, me=me, flat=flat, under=low and touch, opt=sorted(opt))
def choose(b, name, r):
    """잡을 자리마다 손목을 돌려 확인 사진을 찍고, 팔이 닿으면 그 자리로 정함"""
    n, p, me, flat = r["n"], r["p"], r["me"], r["flat"]
    if not (flat and r["opt"][0][4] == 22.5):
        if b.free == 0: b.free = empty_spot(b)
        if b.free is None: b.whys.append(f"{n}번: 눕혀 놓을 빈자리(12 x 10 cm)가 없음"); return None
    for *_, y, off, hg, th in r["opt"]:
        if hits_board(me + unit(y) * off, y): continue                                                      # 높은 판에 닿을 자리는 돌려 보지도 않음
        t = me - unit(y) * 35; H = surf(WHITE, *t) + LOOK
        try:
            if not travel(b, "젠가 방향으로 손목 돌리기", t, H, y): rest(b); b.move("젠가 위로", (*t, H), 180); turn(b, t, H, y)
            c = J.pose_fit([(b.photo(f"{name}_{n}_check"), view(t, y))], *me, p["ang"], h=(p["ha"], p["hb"]), sx=2.5, sa=2.); dx = np.array([c["x"], c["y"]]) - me; da = c["ang"] - p["ang"]; print(f"   확인: 각도 {da:+.1f}도, 자리 {np.hypot(*dx):.1f} mm 고침")
            if c["score"] < .3 or np.hypot(*dx) > 6 or abs(da) > 6: b.whys.append(f"{n}번: 확인 사진과 안 맞음"); rest(b); return None
            y = angdiff(y + da, 0); g = me + dx + unit(y) * off * np.cos(th * D); q, m, e = check(b.q(), hand(tilted_tip(g, hg, y, th, 35), y, th))
            if not e: q, m, e = check(q, hand(tilted_tip(g, hg, y, th, 0), y, th))
            if not e: e = check(q, hand((*g, surf(WHITE, *g) + LOOK), y, 0))[2]
            if e or m < -15 or hits_board(g, y): raise Stop("닿지 않음")
            b.off = off; b.flat = flat and off == 22.5; return g, hg, y, th
        except Stop as x:
            if not unreachable(x): raise
            rest(b)
    b.whys.append(f"{n}번: 팔이 닿기 어렵거나 높은 판에 너무 가까움"); return None
def view(t, y=180.):
    """그 자리에서 찍은 사진에서 (로봇 X, Y, 판 위 높이) -> px"""
    r = rot(np.array([0, 0, 1.]), (y - 180) * D)[:2, :2]; C = np.array(cfg["C"]); M = np.array(cfg["M"]) @ r.T; k = J.scale(1); t = np.array(t, float); CAM_D = J.CAM_H
    f = lambda P: (C + (P[:, :2] - t) @ M.T) * k * ((CAM_D - 15) / (CAM_D - P[:, 2]))[:, None] + [640, 512]
    f.eye = np.r_[t - np.linalg.solve(M, C), CAM_D]; return f
def draw_pose(im, f, p, name):
    u = np.array([np.cos(p["ang"] * D), np.sin(p["ang"] * D)]); v = np.array([-u[1], u[0]]); s = (p["ha"] - p["hb"]) / 75; c = np.sqrt(max(0, 1 - s * s)); o = im.copy()
    q = np.array([[*(np.array([p["x"], p["y"]]) + u * e * 37.5 * c + v * w * 12.5), (p["ha"] + p["hb"]) / 2 + e * 37.5 * s] for e, w in ((1, 1), (1, -1), (-1, -1), (-1, 1))]); cv2.polylines(o, [f(q).round().astype(int)], True, (0, 170, 0), 2, cv2.LINE_AA); cv2.imwrite(f"photos/{name}.png", o)
def below(vs, wood, ft, tip):
    """손가락이 내려갈 자리(ft)에 보이는 나무가 모두 손끝 높이보다 3 mm 넘게 낮은가. 두 사진에서 같은 점이 같은 색으로 보이는 높이를 찾아 봄. 애매하면 False"""
    c = ft.mean(0); e1 = ft[0] - ft[3]; e2 = ft[0] - ft[1]; g = [(cv2.GaussianBlur(im, (0, 0), 1.), f) for im, f in vs]
    for a0 in (-.33, 0., .33):                                      # 손가락 자리를 세 칸으로 나눠 칸마다
        long, short = (e1, e2) if np.linalg.norm(e1) > np.linalg.norm(e2) else (e2, e1); q = np.array([c + long * (a0 + u) + short * v for u in np.linspace(-.25, .25, 17) for v in np.linspace(-.7, .7, 21)]); cost = []; hs = np.arange(3., 62., 1.5)
        see = [f(np.c_[q, np.full(len(q), 15.)]).round().astype(int) for _, f in g]; w = [wood[np.clip(see[0][:, 1], 0, 1023), np.clip(see[0][:, 0], 0, 1279)] > 0][0]
        if w.mean() < .08: continue
        for h in hs:
            A, B = (cv2.remap(im, *(f(np.c_[q, np.full(len(q), h)]).astype(np.float32).T.reshape(2, -1, 1)), cv2.INTER_LINEAR).reshape(-1, 3).astype(float) for im, f in g); cost.append(np.abs(A - B).mean())
        cost = np.array(cost); lo = cost[hs < tip - 3]; hi = cost[hs >= tip - 3]
        if not len(lo) or lo.min() * 1.25 + .3 > hi.min(): return False
    return True
def empty_spot(b):
    """전체 사진에서 젠가를 눕혀 놓을 빈자리 -> (X, Y, 손목 방향). 젠가와 벌린 손가락이 들어가고 둘레 6 mm 가 비어야 함"""
    s4 = lambda m: cv2.resize(m.astype(np.uint8), None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA); mk = cv2.dilate(b.mk, np.ones((4, 4), np.uint8)); wood = s4(mk) > 0; pl = cv2.morphologyEx(J.plate_mask(b.im), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)); plate = s4(pl) > 0
    k = J.scale(1); dist = cv2.distanceTransform((~wood).astype(np.uint8), cv2.DIST_L2, 5) * 4 / k; z = np.zeros(wood.shape, np.uint8); can = []; C = np.array(cfg["C"]); M = np.array(cfg["M"])
    for a in (180., 150., -150., 120., -120., 90., -90.):
        for x in np.arange(-710, -470, 12.):
            for y in np.arange(-365, -200, 12.):
                q = (((J._corners(x, y, a, 87, 92) - SURVEY) @ M.T + C) * k + [640, 512]) / 4
                if (q < 0).any() or (q[:, 0] >= 319).any() or (q[:, 1] >= 255).any(): continue
                q = q.round().astype(int); z[:] = 0; cv2.fillConvexPoly(z, q, 1); i = z > 0
                if wood[i].any() or plate[i].mean() < .985: continue
                c = q.mean(0).astype(int); can.append((min(float(dist[c[1], c[0]]), 90.) - abs(angdiff(a, 180)) / 6 - .03 * np.hypot(x + 560, y + 285), x, y, a))
    for _, x, y, a in sorted(can, reverse=True):                   # 좋은 자리부터, 팔이 닿는 첫 자리
        c = np.array([x, y]); e1 = c + unit(a) * 22.5; H = surf(WHITE, *e1) + LOOK; t = angdiff(a, 180)
        if hits_board(e1, a): continue
        j, _, e = check(b.q(), hand((*e1, H), 180, 0))
        for d in ((np.sign(t) * 45, t) if t else ()):
            if not e: j, _, e = check(j, hand((*e1, H), 180 + d, 0))
        if not e and not check(j, hand((*(c - unit(a) * 35), H), a, 0))[2]: return x, y, a
    return None
def lay_flat(b, name):
    """들고 있는 젠가를 빈자리에 눕혀 놓고, 그 자리에서 다시 찍어 정확히 잡음 -> (잡은 자리, 손목 방향)"""
    x, y, a = b.free; c = np.array([x, y]); k = np.array([np.cos(a * D), np.sin(a * D)]); g = c + k * b.off; zw = surf(WHITE, *g); H = zw + LOOK
    if not travel(b, "빈자리 위로", g, H, a): rest(b); b.move("빈자리 위로", (*g, H), 180); turn(b, g, H, a)
    b.move("빈자리로 내리기", (*g, zw + LOW + 20), a); b.move("조금 위에서 놓아 평평하게 눕히기", (*g, zw + T_GAP + LAY), a, 0, SLOW, -15); b.grip("open"); b.move("위로 빠지기", (*g, zw + LOW + 10), a, 0, SLOW, -15); b.move("위로", (*g, H), a)
    r = align(b, c, a, name + "_flat")
    if r is None: raise Stop("눕혀 놓은 젠가를 못 찾음. photos 폴더의 _flat 사진을 보내 주세요")
    c, y = r; p = c + np.array([np.cos(y * D), np.sin(y * D)]) * 22.5; pick_at(b, p, y); return p, y
def beside(vs, wood, ring, me, q, bl):
    """닿아 있는 나무가 모두 '바닥에 평평하게 누운, 윗면이 다 보이는 젠가'인가 (위에 걸친 것이 없는가)"""
    w = wood.copy()
    for o in bl:
        c = to_robot(SURVEY, (o.x, o.y))
        if o is q or np.hypot(*(c - me)) > 85: continue
        p = J.pose_fit(vs, *c, ang_robot(o.ang)); t = np.degrees(np.arcsin(np.clip((p["ha"] - p["hb"]) / 75, -1, 1)))
        if abs(t) > 5 or (p["ha"] + p["hb"]) / 2 > 20 or p["score"] < .42: continue
        cv2.fillConvexPoly(w, cv2.convexHull(vs[0][1](np.array([[*z, h_] for h_ in (0., 16.) for z in J._corners(p["x"], p["y"], p["ang"], 80, 30)])).astype(np.float32)).round().astype(int), 0)
    return (w[ring > 0] > 0).sum() <= 25
def tilted_tip(g, hg, y, th, back):
    """윗면의 잡을 점 g(판 위 hg)에서 윗면에 수직으로 11 mm 들어간 손끝. back = 그 방향으로 물러난 거리"""
    a = np.array([np.cos(y * D) * np.sin(th * D), np.sin(y * D) * np.sin(th * D), -np.cos(th * D)]); return tuple(np.array([g[0], g[1], surf(WHITE, *g) + hg]) + a * (11 - back))
def pick_tilted(b, g, hg, y, th):
    zw = surf(WHITE, *g); H = zw + LOOK; b.grip("open"); b.move(f"손목을 {th:.0f}도 기울여 젠가 위 3 cm", tilted_tip(g, hg, y, th, 41), y, th); p = tilted_tip(g, hg, y, th, 0); b.move("기울어진 방향 그대로 천천히", p, y, th, SLOW, -15)
    b.grip("close"); b.move("천천히 들어 올리기", (p[0], p[1], p[2] + 60), y, th, SLOW, -15); b.move("위로", (*g, H), y)
def align(b, c, y, name):
    """손목을 젠가 각도로 돌린 자세에서 찍어 각도와 자리를 고침. 앞 사진과 A_OK, E_OK 안에서 맞으면 이 사진 값으로 끝, 아니면 다시. 첫 장에서 놓치면 None"""
    for n in range(1, 7):
        k = np.array([np.cos(y * D), np.sin(y * D)]); t = c - k * 35; H = surf(WHITE, *t) + LOOK
        if not travel(b, f"젠가 위로 가며 각도 맞추기 {n}", t, H, y):                        # 한 번에 못 가면 원래 순서대로: 옮기기 -> 돌리기
            M = ready(b)
            if M[0, 3] > -420: rest(b); b.move("흰 판 쪽으로", (*SURVEY, surf(WHITE, *SURVEY) + LOOK), 180); M = ready(b)
            k0 = -M[:3, 0]; y0 = float(np.degrees(np.arctan2(k0[1], k0[0]))); b.move(f"각도 맞추기 {n}", (*t, H), y0); turn(b, t, H, y)
        im = b.photo(f"{name}_align{n}")
        r = rot(np.array([0, 0, 1.]), (y - 180) * D)[:2, :2]; Mi = np.linalg.inv(np.array(cfg["M"])); best = None
        for q in J.detect(im, near=(*(np.array(cfg['C']) + np.array(cfg['M']) @ r.T @ (c - t)), 25))[0]:
            w = t + r @ Mi @ (np.array([q.x, q.y]) - np.array(cfg["C"])); da = (ang_robot(q.ang) + y - 180 - y + 90) % 180 - 90; e = np.hypot(*(w - c))
            if e < 12 and abs(da) < 20 and (best is None or e < best[0]): best = (e, w, da)
        if best is None:
            if n == 1: return None
            raise Stop("각도를 맞추다가 젠가를 놓침. photos 폴더의 마지막 align 사진을 보내 주세요")
        e, w, da = best; print(f"   각도 맞추기 {n}: 각도 {da:+.1f}도, 자리 {e:.1f} mm 어긋남")
        c = w
        if (abs(da) <= 1.1 and e <= 1.3) or (n >= 4 and abs(da) <= 2 and e <= 2): return c, angdiff(y + da / 2, 0)
        y = angdiff(y + da, 0)
        if abs(da) <= A_OK and e <= E_OK: return c, y               # 서로 다른 자리에서 찍은 두 사진이 맞음 -> 마지막에 본 값으로 집음
    raise Stop("여섯 번 고쳐도 각도가 안 맞음. photos 폴더의 align 사진들을 보내 주세요")
def hits_board(p, yaw):
    """잡으러 내려갔을 때 손목이나 카메라가 높은 판에 25 mm 안으로 가까워지나"""
    k = np.array([np.cos(yaw * D), np.sin(yaw * D)]); lo = HIGH[:, :2].min(0) - 22; hi = HIGH[:, :2].max(0) + 22
    return any(np.linalg.norm(np.maximum(np.maximum(lo - c, c - hi), 0)) < r + 25 for c, r in ((p, 48), (p + k * 67, 43)))

carry, place = timed("@세우고 다시 잡기")(carry), timed("@놓기")(place)
def main():
    global LT
    mode = sys.argv[1] if len(sys.argv) > 1 else ""; N = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    if mode not in ("line", "push", "look", "tilt"): print(__doc__); return
    b = Bot()
    try:
        if not os.path.exists(CFG): print("real_cam.json 이 없습니다. 먼저  python real_vision.py teach"); return
        cfg.update(json.load(open(CFG))); LT = cfg["lt"]; set_scale(cfg["s1"]); rise(b); M = ready(b)
        if M[0, 3] > -420: b.move("흰 판 쪽으로", (*SURVEY, zh() + 120), 180)
        rest(b)
        if mode == "look": survey(b, "look"); return
        if mode == "tilt":
            b.nopush = True; survey(b, "tilt"); g = tilted(b, "tilt"); rest(b)
            print(f"\n  잡을 곳: X {g[0][0]:.0f}  Y {g[0][1]:.0f}  높이 {g[1]:.0f} mm, 손목을 {g[3]:.0f}도 기울임" if g else "\n  집을 수 있는 것이 없음. " + " / ".join(b.whys)); return
        sure = lambda t: input(f"  {t} 그리퍼가 비었고, 비상정지에 손이 있고, 팔 범위에 사람이 없으면 yes: ").strip().lower() == "yes"
        if mode == "push":
            S = json.load(open("real_line.json")); N = min(N or len(S), len(S))
            if N < 2: print("도미노가 2개 이상이어야 합니다")
            elif sure(f"1번부터 {N}번까지 서 있는 것을 쓰러뜨립니다."): topple(b, S, N)
            return
        i = int(input("선 위에 이미 서 있는 도미노 개수 (없으면 0): ").strip() or 0) if N else 0; S = json.load(open("real_line.json")) if i else read_line(b)
        if not N: return
        N = min(N, len(S))
        if not sure(f"그림의 1번부터 {N}번까지 세웁니다."): return
        while i < N:
            CLK.clear(); LAP[0] = time.time(); print(f"\n===== {i + 1}/{N}번째 젠가 ====="); xy, yaw = timed("@찾아서 집기")(get)(b, f"line_{i + 1}"); carry(b, xy, yaw); place(b, i, S[i]); i += 1; print(f"   {i}개째 놓음"); lap(i)
        rest(b); print(f"\n{i}개 세웠습니다."); finish(b, S, i)
    except Stop as e:
        print(f"\n멈춤: {e}")
        if "충돌" in str(e) or "보호 정지" in str(e): print("콘티에서 복구하고 그리퍼를 위로 올린 뒤 다시 실행하세요.")
        if b.hand == "close": print("그리퍼에 젠가가 있으면 손으로 빼 주세요.")
    except KeyboardInterrupt: b.r.stop_motion(); print("\n사람이 멈춤")
if __name__ == "__main__": main()
