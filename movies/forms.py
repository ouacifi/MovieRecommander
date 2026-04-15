# forms.py
from django import forms
from django.contrib.auth.models import User

class UserForm(forms.ModelForm):
    password = forms.CharField(widget=forms.PasswordInput(), required=False, 
                               help_text="Laissez vide pour garder le mot de passe actuel lors de la modification")
    
    class Meta:
        model = User
        fields = ['username', 'email', 'first_name', 'last_name', 'is_staff', 'is_active']
    
    def clean_password(self):
        password = self.cleaned_data.get('password')
        if self.instance.pk and not password:
            return self.instance.password
        return password

class RatingForm(forms.Form):
    RATING_CHOICES = [(i, f'{i} étoiles') for i in range(1, 6)]
    rating = forms.ChoiceField(choices=RATING_CHOICES, widget=forms.RadioSelect)