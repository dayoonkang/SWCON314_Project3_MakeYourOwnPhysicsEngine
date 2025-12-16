import pygame
import math
import random

# 화면 크기
W, H = 800, 600
FPS = 60

# 색깔
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
RED = (255, 0, 0)
GREEN = (0, 255, 0)
CYAN = (0, 255, 255)

# 물리 설정
PHYSICS_SUBSTEPS = 16 
MAX_OBJS = 15 

# ==========================================
# Math Utils
# ==========================================
def dot(v1, v2):
    return v1[0]*v2[0] + v1[1]*v2[1]

def normalize(v):
    mag = math.sqrt(v[0]**2 + v[1]**2)
    if mag == 0: return (0, 0)
    return (v[0]/mag, v[1]/mag)

# 점 회전시키기
def rotate_pts(points, x, y, ang):
    new_pts = []
    ca = math.cos(ang)
    sa = math.sin(ang)
    for px, py in points:
        nx = px * ca - py * sa
        ny = px * sa + py * ca
        new_pts.append((nx + x, ny + y))
    return new_pts

# ==========================================
# Physics Core
# ==========================================
class RigidBody:
    def __init__(self, x, y, shape, mass=1.0, col=WHITE, fric=1.0, is_user=False):
        self.pos = [x, y]
        self.vel = [0.0, 0.0]
        self.acc = [0.0, 0.0]
        
        self.angle = 0.0
        self.ang_vel = 0.0
        
        self.mass = mass
        self.color = col
        self.shape_local = shape # 로컬 좌표계 점들
        self.shape_world = []    # 월드 좌표계 (회전/이동 적용)
        
        self.friction = fric
        self.is_user = is_user

    def add_force(self, fx, fy):
        self.acc[0] += fx / self.mass
        self.acc[1] += fy / self.mass

    def update(self, dt):
        # 속도 적분
        self.vel[0] += self.acc[0] * dt
        self.vel[1] += self.acc[1] * dt
        
        # 마찰
        self.vel[0] *= self.friction
        self.vel[1] *= self.friction

        # 속도 제한 (너무 빠르면 벽 뚫음)
        spd = math.hypot(self.vel[0], self.vel[1])
        limit = 10.0
        if spd > limit:
            ratio = limit / spd
            self.vel[0] *= ratio
            self.vel[1] *= ratio

        # 각속도 제한
        self.ang_vel = max(min(self.ang_vel, 0.5), -0.5)

        # 소행성이 멈추면 재미없으니까 살짝 밀어줌
        if not self.is_user:
            if spd < 0.2:
                if spd == 0:
                    rr = random.random() * 6.28
                    self.vel[0] = math.cos(rr) * 0.2
                    self.vel[1] = math.sin(rr) * 0.2
                else:
                    k = 0.2 / spd
                    self.vel[0] *= k
                    self.vel[1] *= k

        # 위치 적용
        self.pos[0] += self.vel[0] * dt
        self.pos[1] += self.vel[1] * dt
        
        self.angle += self.ang_vel * dt
        if self.is_user:
            self.ang_vel *= 0.98 # 플레이어는 회전 감속 좀 쎄게
        else:
            self.ang_vel *= self.friction
            
        self.acc = [0, 0] # 리셋
        
        # 월드 좌표 계산
        self.shape_world = rotate_pts(self.shape_local, self.pos[0], self.pos[1], self.angle)

        # 화면 밖 처리 (플레이어만 바운스)
        if self.is_user:
            m = 20
            if self.pos[0] < m: 
                self.pos[0] = m; self.vel[0] *= -0.5
            elif self.pos[0] > W - m:
                self.pos[0] = W - m; self.vel[0] *= -0.5
            
            if self.pos[1] < m:
                self.pos[1] = m; self.vel[1] *= -0.5
            elif self.pos[1] > H - m:
                self.pos[1] = H - m; self.vel[1] *= -0.5

    def draw(self, surf):
        if len(self.shape_world) > 2:
            pygame.draw.polygon(surf, self.color, self.shape_world, 2)
            if self.is_user:
                # 앞머리 표시
                pygame.draw.line(surf, self.color, self.shape_world[0], self.shape_world[1], 2)

# SAT 충돌 감지용 축 계산
def get_axes(poly):
    axes = []
    cnt = len(poly)
    for i in range(cnt):
        p1 = poly[i]
        p2 = poly[(i + 1) % cnt]
        edge = (p2[0] - p1[0], p2[1] - p1[1])
        # 법선 벡터 (직교)
        normal = (-edge[1], edge[0])
        axes.append(normalize(normal))
    return axes

# 투영
def project(poly, axis):
    min_val = float('inf')
    max_val = float('-inf')
    for p in poly:
        proj = dot(p, axis)
        if proj < min_val: min_val = proj
        if proj > max_val: max_val = proj
    return min_val, max_val

# SAT 메인 로직
def check_collision(o1, o2):
    poly1 = o1.shape_world
    poly2 = o2.shape_world
    
    overlap = 999999
    mtv = (0, 0) # Minimum Translation Vector
    
    axes = get_axes(poly1) + get_axes(poly2)

    for ax in axes:
        mn1, mx1 = project(poly1, ax)
        mn2, mx2 = project(poly2, ax)

        # 안 겹침
        if mx1 < mn2 or mx2 < mn1:
            return False, (0,0), 0

        # 겹치는 구간 길이
        ov = min(mx1, mx2) - max(mn1, mn2)
        if ov < overlap:
            overlap = ov
            mtv = ax

    # 방향 보정 (o1 -> o2)
    c_vec = (o2.pos[0] - o1.pos[0], o2.pos[1] - o1.pos[1])
    if dot(c_vec, mtv) < 0:
        mtv = (-mtv[0], -mtv[1])

    return True, mtv, overlap

# 충돌 반응 (Impulse)
def resolve(b1, b2, normal, pen_depth):
    # 상대 속도
    rvx = b2.vel[0] - b1.vel[0]
    rvy = b2.vel[1] - b1.vel[1]
    vel_n = dot((rvx, rvy), normal)
    
    if vel_n > 0: return 0 # 멀어지는 중

    # 반발계수
    e = 0.5
    if b1.friction == 1.0 and b2.friction == 1.0:
        e = 1.0

    j = -(1 + e) * vel_n
    j /= (1 / b1.mass + 1 / b2.mass)

    ix = j * normal[0]
    iy = j * normal[1]

    # 속도 변경
    b1.vel[0] -= ix / b1.mass
    b1.vel[1] -= iy / b1.mass
    b2.vel[0] += ix / b2.mass
    b2.vel[1] += iy / b2.mass
    
    # 충돌하면 살짝 돔
    t = random.uniform(-0.5, 0.5) 
    b1.ang_vel += t / b1.mass
    b2.ang_vel += t / b2.mass

    # 위치 보정 (안하면 끼임)
    corr = max(pen_depth - 0.01, 0) / (1/b1.mass + 1/b2.mass) * 1.01
    cx = corr * normal[0]
    cy = corr * normal[1]
    
    b1.pos[0] -= cx / b1.mass
    b1.pos[1] -= cy / b1.mass
    b2.pos[0] += cx / b2.mass
    b2.pos[1] += cy / b2.mass

    return abs(j)

# ==========================================
# Game Logic
# ==========================================
def gen_poly(r):
    pts = []
    n = random.randint(5, 7)
    for i in range(n):
        th = math.radians(360/n * i)
        d = r * random.uniform(0.7, 1.3)
        pts.append((math.cos(th)*d, math.sin(th)*d))
    return pts

def spawn_rock():
    # 벽 밖에서 스폰
    side = random.randint(0, 3)
    margin = 80
    if side == 0:   x, y = random.randint(0, W), -margin
    elif side == 1: x, y = W + margin, random.randint(0, H)
    elif side == 2: x, y = random.randint(0, W), H + margin
    else:           x, y = -margin, random.randint(0, H)

    # 중앙 쪽으로 날리기
    tx = random.randint(100, W - 100)
    ty = random.randint(100, H - 100)
    
    dx, dy = tx - x, ty - y
    l = math.sqrt(dx*dx + dy*dy)
    spd = random.uniform(0.5, 1.5)
    
    s = random.randint(30, 60)
    rock = RigidBody(x, y, gen_poly(s), mass=s, col=GREEN, fric=1.0)
    rock.vel = [(dx/l)*spd, (dy/l)*spd]
    rock.ang_vel = random.uniform(-0.1, 0.1)
    
    return rock

def break_rock(rock, force):
    frags = []
    if rock.mass < 15: return frags # 너무 작으면 끝

    n = random.randint(2, 4)
    for _ in range(n):
        nm = rock.mass / 2.0
        if nm < 8: continue

        frag = RigidBody(rock.pos[0], rock.pos[1], gen_poly(nm), mass=nm, col=GREEN, fric=1.0)
        
        # 쾅 하고 퍼지는 속도
        bs = min(force * 0.1, 5.0) 
        a = random.random() * 6.28
        
        frag.vel[0] = rock.vel[0] + math.cos(a) * bs
        frag.vel[1] = rock.vel[1] + math.sin(a) * bs
        frag.ang_vel = random.uniform(-0.3, 0.3)
        
        frags.append(frag)
    return frags

def run_game():
    pygame.init()
    screen = pygame.display.set_mode((W, H))
    pygame.display.set_caption("Physics Test")
    clock = pygame.time.Clock()

    # 플레이어 기체
    ship_geo = [(20, 0), (-15, 15), (-5, 0), (-15, -15)]
    player = RigidBody(W//2, H//2, ship_geo, mass=3, col=CYAN, fric=0.998, is_user=True)

    objs = []
    for _ in range(5):
        objs.append(spawn_rock())

    running = True
    while running:
        dt = 1.0 / PHYSICS_SUBSTEPS 
        
        for e in pygame.event.get():
            if e.type == pygame.QUIT: running = False

        keys = pygame.key.get_pressed()
        
        # Sub-stepping loop
        for _ in range(PHYSICS_SUBSTEPS):
            # Input
            if keys[pygame.K_LEFT]: player.angle -= 0.08 * dt
            if keys[pygame.K_RIGHT]: player.angle += 0.08 * dt
            if keys[pygame.K_UP]:
                acc = 0.2
                rad = player.angle
                player.add_force(math.cos(rad)*acc, math.sin(rad)*acc)
            
            player.update(dt)
            for o in objs:
                o.update(dt)
            
            # Collision Check
            new_stuff = []
            remove_q = []

            # 모든 쌍 검사
            targets = [player] + objs
            L = len(targets)
            
            for i in range(L):
                for j in range(i + 1, L):
                    A = targets[i]
                    B = targets[j]
                    
                    hit, norm, d = check_collision(A, B)
                    if hit:
                        imp = resolve(A, B, norm, d)
                        
                        # 파괴 로직
                        if imp > 1.0: 
                            if A.is_user and not B.is_user:
                                if B not in remove_q:
                                    remove_q.append(B)
                                    new_stuff.extend(break_rock(B, imp))
                            elif B.is_user and not A.is_user:
                                if A not in remove_q:
                                    remove_q.append(A)
                                    new_stuff.extend(break_rock(A, imp))

            # 리스트 정리
            for r in remove_q:
                if r in objs: objs.remove(r)
            
            objs.extend(new_stuff)

        # 화면 밖으로 나간 애들 정리
        for o in objs[:]:
            m = 100
            if (o.pos[0] < -m or o.pos[0] > W+m or o.pos[1] < -m or o.pos[1] > H+m):
                objs.remove(o)
        
        # 리젠
        if len(objs) < MAX_OBJS:
            if random.random() < 0.02: 
                objs.append(spawn_rock())

        # Render
        screen.fill(BLACK)
        player.draw(screen)
        for o in objs:
            o.draw(screen)

        pygame.display.flip()
        clock.tick(FPS)

    pygame.quit()

if __name__ == "__main__":
    run_game()