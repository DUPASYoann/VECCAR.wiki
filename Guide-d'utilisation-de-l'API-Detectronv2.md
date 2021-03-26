# Ressources
 
Voici une liste de lien pour diverse ressources et documentation pour mieux comprendre le fonctionnement de l'API :
* [Documentation officiel](https://detectron2.readthedocs.io/en/latest/)
* [Github](https://github.com/facebookresearch/detectron2)
* [Un notebook tutoriel](https://colab.research.google.com/drive/16jcaJoc6bCFAQ96jDe2HwtXj7BMD_-m5#scrollTo=tjbUIhSxUdm_)
* [Article medium]( https://medium.com/@hirotoschwert/digging-into-detectron-2-47b2e794fabd)
* [Article medium : Detectron Transfer Learning with PASCAL VOC 2007 dataset](https://medium.com/@royhuang_87663/detectron-transfer-learning-with-pascal-voc-2007-dataset-73bacf43dfbd)


# Ma comprehension du detectronv2

## Ajout d'un dataset

Pour pouvoir ajouter un dataset dans detectron, il faut :
 
### Regarder les spécifications des données d'entrées (sa nature, ses propriétés) :

Pour le projet, il s'agit d'image de taille 1024x512, en format PNG

### Regarder les spécifications des verités terrains (sa nature, ses propriétes) :

Pour le projet, il s'agit d'image en niveau de gris ou chaque valeur du pixel correspond à la classe

### Déclaration de la base de données à detectron : 

```python
   DatasetCatalog.register("name_of_dataset", lambda d=d: get_dicts_from_dataset())
```
La fonction `get_dicts_from_dataset()` doit retourner un dictionnaire contenant l'ensemble du dataset avec ses certains attributs (voir [documentation](https://detectron2.readthedocs.io/en/latest/tutorials/datasets.html))

### Configuration des métadonnées

```python
   MetadataCatalog.get("name_of_dataset").set(stuff_classes=["background", "foret", "autoroute", "route"],
                                              evaluator_type="sem_seg",
                                              stuff_colors=[(140, 34, 140), (34, 139, 34), (255, 20, 147),
                                                            (218, 165, 32)])
```
* `stuff_classes` : nom des classes
* `evaluator_type` : nom de l'évaluateur -> selection de l'évaluateur pour mesurer les performances du modèle (voir [trainer.py](https://github.com/DUPASYoann/VECCAR/blob/main/deeplab/trainer.py))
* `stuff_colors` : couleurs utilisées pour la visualisation
