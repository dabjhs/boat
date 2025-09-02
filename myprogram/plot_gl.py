import csv
import sys
from OpenGL.GL import *
from OpenGL.GLUT import *
from OpenGL.GLU import *

# CSVから座標を読み込む
csv_file = "logs/trajectory_log_1693238035.csv"  # ここを自分のCSVに変更
trajectory = []

with open(csv_file, newline='') as f:
    reader = csv.DictReader(f)
    for row in reader:
        x = float(row["x"])
        y = float(row["y"])
        z = float(row["z"])
        trajectory.append((x, y, z))

# OpenGL初期設定
window_width = 800
window_height = 600
rotation_angle = 0.0

def init_gl():
    glClearColor(0.95, 0.95, 0.95, 1.0)
    glEnable(GL_DEPTH_TEST)
    glPointSize(5.0)
    glLineWidth(2.0)

def display():
    global rotation_angle
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
    glLoadIdentity()
    
    # カメラ設定
    gluLookAt(5,5,10, 0,0,0, 0,1,0)  # 視点
    glRotatef(rotation_angle, 0, 1, 0)  # 回転

    # 軌跡を描画
    glColor3f(1.0, 0.0, 0.0)
    glBegin(GL_LINE_STRIP)
    for x, y, z in trajectory:
        glVertex3f(x, y, z)
    glEnd()

    # 現在位置を描画
    if trajectory:
        glColor3f(0.0, 0.0, 1.0)
        glBegin(GL_POINTS)
        glVertex3f(*trajectory[-1])
        glEnd()

    glutSwapBuffers()
    rotation_angle += 0.2

def reshape(w, h):
    glViewport(0, 0, w, h)
    glMatrixMode(GL_PROJECTION)
    glLoadIdentity()
    gluPerspective(45, w/h, 0.1, 100.0)
    glMatrixMode(GL_MODELVIEW)

def timer(value):
    glutPostRedisplay()
    glutTimerFunc(16, timer, 0)  # 約60FPS

if __name__ == "__main__":
    glutInit(sys.argv)
    glutInitDisplayMode(GLUT_DOUBLE | GLUT_RGB | GLUT_DEPTH)
    glutInitWindowSize(window_width, window_height)
    glutCreateWindow(b"Trajectory Viewer")
    init_gl()
    glutDisplayFunc(display)
    glutReshapeFunc(reshape)
    glutTimerFunc(0, timer, 0)
    glutMainLoop()
