from django.contrib import admin
from .models import MissingPerson

@admin.register(MissingPerson)
class MissingPersonAdmin(admin.ModelAdmin):
    list_display = ('name', 'age', 'status', 'last_seen_location', 'created_at')
    search_fields = ('name', 'last_seen_location', 'description')
    list_filter = ('status',)
