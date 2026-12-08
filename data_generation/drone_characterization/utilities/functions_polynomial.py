import numpy as np

def poly0(x, a):
    return a * np.ones_like(x)

def poly1(x, a, b):
    return a * x + b

def poly1_bias000(x, a):
    return a * x

def poly1_bias025(x, a):
    return a * x + 0.25

def poly1_bias050(x, a):
    return a * x + 0.5

def poly1_bias689(x, a):
    return a * x + 0.6893

def poly2_bias000(x, a, b):
    return a * x**2 + b * x

def poly2_quad(x, a, b):
    return a * x**2

def poly2_sqrt(x, a):
    return a * np.sqrt(x)