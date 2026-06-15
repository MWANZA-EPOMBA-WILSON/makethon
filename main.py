from transformers import pipeline



classifier = pipeline("image-classification", model="wambugu71/crop_leaf_diseases_vit")


result = classifier("ok.jpeg")


# Récupérer le meilleur résultat (le premier de la liste)
meilleure_prediction = result[0]
nom_maladie = meilleure_prediction['label']
score = round(meilleure_prediction['score'] * 100, 2)

print(f"Diagnostic : {nom_maladie} (Confiance : {score}%)")

# Prochaine étape : Utiliser 'nom_maladie' pour chercher des infos sur une API Wikipédia !