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

## Configuration du modèle

Pour pouvoir configurer un modèle il faut : 

### Fichier de configuration YAML

Le fichier de configuration YAML regroupe les paramètres du modèle et de l'entraînement. Pour en savoir plus sur les paramètres il suffit de consulter cette [page](https://detectron2.readthedocs.io/en/latest/tutorials/configs.html) et cette [page](https://detectron2.readthedocs.io/en/latest/modules/config.html#config-references)

### Package DeepLab

Le package DeepLab contient l'ensemble des classes qui spécifie l'architecture du modèle.

## Entraînement

Pour pouvoir lancer un entraînement, il faut utiliser un entraîneur. On indique le fichier de configuration du modèle. 

Si on veut reprendre l'entraînement à partir d'un checkpoint ou d'un modèle il suffit de spécifié `resume` à `True`.

Dans VECCAR, `Trainer` est une classe issue de la classe abstraite `DefaultTrainer` (plus d'info [ici](https://detectron2.readthedocs.io/en/latest/tutorials/training.html) et [ici](https://detectron2.readthedocs.io/en/latest/modules/engine.html))

```python
   trainer = Trainer(cfg)
   trainer.resume_or_load(resume=False)
   trainer.train()
```

## Evaluation

Pour pouvoir évaluer un modèle, il suffit d'appeler la commande `.test()` à partir d'un `Trainer`. Lors de la création d'un `Trainer`, on lui spécifie un objet de la classe `Evaluator`. C'est lui qui sera chargé d'effectuer les calculs des performances du modèle à partir des métriques spécifié dans l'objet `Evaluator`

```python
   model = Trainer.build_model(cfg)
   DetectionCheckpointer(model, save_dir=cfg.OUTPUT_DIR).resume_or_load(
       cfg.MODEL.WEIGHTS, resume=args.resume
   )
   res = Trainer.test(cfg, model)
```

## Prédiction

Pour la prédiction on utilise un objet `Predictor`, dans l'exemple on utilise un `DefaultPredictor` car il embarque tous ce qu'on a besoin.
On pense à bien spécifié dans le fichier de configuration le nom du modèle.

```python
   pred = DefaultPredictor(cfg)
   outputs = pred(img)
   outputs = outputs["sem_seg"].to("cpu")
   output = torch.argmax(outputs, 0).detach().numpy()
```

* `pred = DefaultPredictor(cfg)` création de l'objet `Predictor`
* `outputs = pred(img)` inférence du modèle et récupération de la sortie
* `outputs = outputs["sem_seg"].to("cpu")` opération nécessaire
* `output = torch.argmax(outputs, 0).detach().numpy()` opération pour récupérer le label de la prédiction et transformation en numpy array

## Visualisation

Pour pouvoir visualiser les résultats obtenues pour un modèle de segmentation sémantique, il suffit d'utiliser la classe `Visualizer`: 

### Depuis le jeu de donnée :
 
```python
   img = cv2.imread(image_file)
   visualizer = Visualizer(img[:, :, ::-1], metadata=metadata, scale=1)
   out = visualizer.draw_dataset_dict(data)
   cv2.imwrite(os.path.join(path, name, out.get_image()[:, :, ::-1])
```

* `img = cv2.imread(image_file)` on lit l'image avec opencv
* `visualizer = Visualizer(img[:, :, ::-1], metadata=metadata, scale=1)` on créé l'objet visualizer en spécifiant les métadatas (voir Ajout d'un dataset)
* `out = visualizer.draw_dataset_dict(data)` on récupère l'image de sortie
* `cv2.imwrite(os.path.join(path, name, out.get_image()[:, :, ::-1])` on sauvegarde l'image

### Depuis une prédiction

```python
   outputs = pred(img)
   outputs = outputs["sem_seg"].to("cpu")
   output = torch.argmax(outputs, 0)
   v = Visualizer(img[:, :, ::-1], metadata=metadata, scale=1)
   out = v.draw_sem_seg(output)
   out = out.get_image()[:, :, ::-1]
   cv2.imwrite(os.path.join(path, f"Img_{i}.jpg"), out)
```
