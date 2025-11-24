# object_detection_project/urls.py
from django.urls import path
from . import views

urlpatterns = [
    path('', views.index, name='index'),  # Main view with video input
    path('detect_objects/', views.detect_objects, name='detect_objects'),  # API for object detection
]
