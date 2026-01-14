
from OpenGL.GL import *
from OpenGL.GLU import *
from OpenGL.GLUT import *

# we will implement zoom level 
# starting at 3.0 so the camera is at (3,3,3)
zoom_level = 3.0

def display():
    global zoom_level
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
    
    #set the modelview matrix
    glMatrixMode(GL_MODELVIEW)
    glLoadIdentity()
    
    # positioned camera has we see multiple faces 
    gluLookAt(zoom_level, zoom_level, zoom_level,
              0.0, 0.0, 0.0,
              0.0, 1.0, 0.0)
    
    # drawing the cube 
    draw_cube()
    
    glutSwapBuffers()

def draw_cube():
    glBegin(GL_QUADS)

    # front face (red color)
    glColor3f(1.0, 0.0, 0.0)
    glVertex3f(-1.0, -1.0,  1.0)
    glVertex3f( 1.0, -1.0,  1.0)
    glVertex3f( 1.0,  1.0,  1.0)
    glVertex3f(-1.0,  1.0,  1.0)

    #back face (green)
    glColor3f(0.0, 1.0, 0.0)
    glVertex3f(-1.0, -1.0, -1.0)
    glVertex3f(-1.0,  1.0, -1.0)
    glVertex3f( 1.0,  1.0, -1.0)
    glVertex3f( 1.0, -1.0, -1.0)

    # Top Face (blue)
    glColor3f(0.0, 0.0, 1.0)
    glVertex3f(-1.0,  1.0, -1.0)
    glVertex3f(-1.0,  1.0,  1.0)
    glVertex3f( 1.0,  1.0,  1.0)
    glVertex3f( 1.0,  1.0, -1.0)

    # Bottom face
    glColor3f(1.0, 1.0, 0.0)
    glVertex3f(-1.0, -1.0, -1.0)
    glVertex3f( 1.0, -1.0, -1.0)
    glVertex3f( 1.0, -1.0,  1.0)
    glVertex3f(-1.0, -1.0,  1.0)

    # Right Face(magnete)
    glColor3f(1.0, 0.0, 1.0)
    glVertex3f( 1.0, -1.0, -1.0)
    glVertex3f( 1.0,  1.0, -1.0)
    glVertex3f( 1.0,  1.0,  1.0)
    glVertex3f( 1.0, -1.0,  1.0)

    #left Face
    glColor3f(0.0, 1.0, 1.0)
    glVertex3f(-1.0, -1.0, -1.0)
    glVertex3f(-1.0, -1.0,  1.0)
    glVertex3f(-1.0,  1.0,  1.0)
    glVertex3f(-1.0,  1.0, -1.0)

    glEnd()

def reshape(width, height):
    # handling window resizing and setup perspective position
    glViewport(0, 0, width, height)
    glMatrixMode(GL_PROJECTION)
    glLoadIdentity()
    aspect_ratio = width / height if height != 0 else 1
    gluPerspective(45.0, aspect_ratio, 0.1, 100.0)
    glMatrixMode(GL_MODELVIEW)
    glLoadIdentity()

def update_zoom(new_zoom_level):
    global zoom_level
    #This function is called when gestrure modifies zoom
    zoom_level = new_zoom_level
    glutPostRedisplay()

def timer(value):
    # timer for continous redrawing
    glutPostRedisplay()
    glutTimerFunc(16, timer, 0)

def init_gl():
    glClearColor(0.2, 0.2, 0.2, 1.0)
    glEnable(GL_DEPTH_TEST)

def main_gl():
    glutInit()
    glutInitDisplayMode(GLUT_DOUBLE | GLUT_RGB | GLUT_DEPTH)
    glutInitWindowSize(800, 600)
    glutCreateWindow(b"3D cube-Gesture zoom")
    init_gl()
    glutDisplayFunc(display)
    glutReshapeFunc(reshape)
    #Register timer for continous updates .
    glutTimerFunc(0, timer, 0)
    glutMainLoop()
