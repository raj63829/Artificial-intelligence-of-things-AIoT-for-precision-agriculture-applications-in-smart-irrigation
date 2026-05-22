from django import template

register = template.Library()

@register.filter
def format_disease(value):
    """
    Formats the disease class name.
    Replaces '___' with ' — ' and '_' with ' '.
    """
    if not isinstance(value, str):
        return value
    return value.replace('___', ' — ').replace('_', ' ')
