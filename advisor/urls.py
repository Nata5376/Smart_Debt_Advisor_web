from django.urls import path
from django.contrib.auth import views as auth_views
from . import views

urlpatterns = [
    path('login/', auth_views.LoginView.as_view(template_name='registration/login.html'), name='login'),
    path('logout/', auth_views.LogoutView.as_view(), name='logout'),
    path('register/', views.register_view, name='register'),

    path('', views.index, name='index'),
    path('dashboard/', views.dashboard, name='dashboard'),
    path('dashboard/<int:sim_id>/', views.dashboard, name='dashboard_detail'),
    path('history/', views.history, name='history'),
    path('history/bayar/<int:sim_id>/', views.mark_paid, name='mark_paid'),
    path('history/hapus/<int:sim_id>/', views.delete_simulation, name='delete_simulation'),
    path('history/urungkan/', views.undo_delete_simulation, name='undo_delete_simulation'),
    path('export/excel/', views.export_excel, name='export_excel'),
    path('export/pdf/', views.export_pdf, name='export_pdf'),
]