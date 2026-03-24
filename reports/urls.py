from django.urls import path
from . import views
from django.conf import settings
from django.conf.urls.static import static

urlpatterns = [
    path('', views.home, name='home'),
    path('add/', views.add_person, name='add_person'),
    path('search/', views.search_by_face, name='search_by_face'),
    path('crowd-search/', views.find_missing_in_crowd, name='find_missing_in_crowd'),
    path('admin-dashboard/', views.admin_dashboard, name='admin_dashboard'),
    path('update-status/<int:pk>/', views.update_status, name='update_status'),
] + static(settings.MEDIA_URL, document_root=settings.MEDIA_ROOT)


