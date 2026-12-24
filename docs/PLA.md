# Pla de rovIA

Document de treball. Darrera revisió: 24 de desembre de 2026.

- [x] Fet i comprovat
- [ ] Pendent

## 1. Què construïm

Una web on tries una foto real d'un rover de Mart, una xarxa neuronal pinta el terreny (sòl, roca mare, sorra, roca gran), cliques on vols anar i apareix una ruta que evita el terreny perillós.

**Pregunta del projecte:** quin terreny pot trepitjar el rover, i quan val més que no es refiï de la xarxa?

**Qui ho necessita:** l'equip que planifica la conducció d'un rover. La decisió és per on passar i quines zones ha de revisar una persona.

**Què no és:** navegació real. La ruta es calcula sobre la foto, amb una geometria aproximada, i la web ho ha de dir clarament.

## 2. Què sabem de les dades

Comprovat el 24 de desembre llegint l'índex i les notes del [zip oficial d'AI4Mars 0.6](https://zenodo.org/records/15995036), sense baixar cap imatge.

| Conjunt | Imatges etiquetades | Qui etiqueta | Ús previst |
|---|---|---|---|
| Curiosity, càmera de navegació | 16.064 | Voluntaris (mínim 3, acord de 2/3) | Entrenament i validació |
| Curiosity, test | 322 | Experts (acord del 100%) | Test final, un sol cop |
| Spirit i Opportunity, test | 204 | Experts | Prova amb altres rovers |
| Perseverance, etiquetes de navegació | 3.827 | Voluntaris | Prova extra; no té test d'experts |

Punts que condicionen el projecte:

- **Hi ha solapament d'ubicació al test oficial.** 171 de les 322 fotos són d'una parada (lloc i trajecte) que també surt a l'entrenament. Si traiem 466 fotos d'entrenament, el solapament desapareix i en queden 15.598.
- **Totes les fotos del test són de llocs que surten a l'entrenament.** Separar també per lloc deixaria només 7.553 fotos. Ho deixem com a comprovació extra, i els altres rovers fan de prova de generalització.
- **La còpia de Hugging Face no serveix per separar per ubicació**, perquè no porta els noms de fitxer. Farem servir el zip oficial.
- **No cal baixar els 16 GB.** El servidor permet demanar trossos del zip: etiquetes d'entrenament 74 MB, etiquetes de test 6 MB, màscares del rover 38 MB, i uns 330 KB per foto.
- **El test és més fàcil que la realitat**, perquè només compta els píxels on tots els experts coincideixen.
- **Les roques grans són molt poques.** Dels píxels etiquetats per entrenar, el 50% són roca mare, el 38% sòl, l'11% sorra i només el 0,9% roca gran. Al test encara n'hi ha menys: el 0,2%.

## 3. Bloquejants

| # | Què ens falta | Què atura | Estat |
|---|---|---|---|
| B1 | Enunciat, rúbrica i data d'entrega | El calendari i el format final | Pendent: preguntar-ho al professor |
| B2 | Permís per baixar les dades | Fases 2 i 4 | Resolt |
| B3 | On es gestiona el DNS de `carles.sh` | Només el subdomini | Resolt: Cloudflare Workers |
| B4 | GPU per als entrenaments llargs | Fase 4 | Resolt: n'hi ha prou amb la RTX 3050 de 4 GB |
| B5 | Dades completes (uns 6 GB) | Fase 4 | Resolt: baixades i reduïdes a 512 píxels |

**Preguntes per al professor:** data i format d'entrega, individual o en equip, si accepta segmentació i models preentrenats, idioma, i si cal declarar l'ús d'eines d'IA.

## 4. Què podem fer i quan

| Sense dades | Amb la mostra (200 MB) | Amb totes les dades i GPU |
|---|---|---|
| Entorn, tests i CI | Exploració i figures | Entrenaments complets |
| Arquitectura de la U-Net | Percentatge de cada classe | Comparació de models |
| Mètriques (IoU, F1) | Codi definitiu de càrrega de dades | Optuna |
| Planificador de rutes | Baseline senzilla | Test final |
| Exportació a ONNX | Sobreajustar un lot, per validar el codi | Prova amb altres rovers |
| Web sencera amb terreny inventat | Web amb fotos i etiquetes reals | Web amb el model real |
| Mesurar la velocitat al navegador | Triar la galeria | Compressió i latència finals |

## 5. Fases

### Fase 0. Fonaments (sense dades)

- [x] Repositori, README i `.gitignore`
- [x] Entorn amb `uv` i versions fixades, compatibles amb Colab
- [x] Mètriques amb tests: IoU per classe, mIoU, F1, ignorant els píxels sense etiqueta (255)
- [x] Generador de terreny inventat (fons, sorra i roques) només per provar el codi
- [x] CI a GitHub que passi els tests a cada push

**Fet quan** els tests passen al teu ordinador i a GitHub.

### Fase 1. Tot el circuit, amb un model sense entrenar (sense dades)

L'objectiu és trobar els problemes de connexió ara, i no l'última setmana.

- [x] U-Net petita en PyTorch, amb un `LightningModule` com els del curs
- [x] Exportació a ONNX i comprovació que dona el mateix que PyTorch
- [x] Planificador de rutes amb tests (secció 7)
- [x] Web mínima: imatge, màscara, clic i ruta
- [x] Executar el model al navegador i mesurar-ne el temps

**Fet quan** cliques a la web i surt una ruta, encara que la màscara no tingui sentit.

### Fase 2. Mostra de dades (local)

- [x] Baixar totes les etiquetes i unes 300 fotos de llocs variats
- [x] Comprovar que foto, etiqueta i màscares encaixen
- [x] Mesurar els píxels de cada classe i els que no tenen etiqueta
- [x] Fixar la partició en un fitxer del repositori: test oficial intacte, validació per llocs sencers i sense les 466 fotos solapades ni 28 més de gairebé al mateix lloc
- [x] Test automàtic que falli si una parada surt a dues particions
- [x] Posar a la web fotos reals amb l'etiqueta humana

**Fet quan** la partició és fixa i la web funciona amb fotos de Mart. En aquest punt ja es pot ensenyar una demo, encara sense IA.

### Fase 3. Primers models (local)

- [x] Baseline trivial: tot és sòl
- [x] Baseline clàssica: Random Forest amb brillantor, textura i alçada a la imatge
- [x] Rutina de la sessió 2: pèrdua inicial, sobreajustar un lot, rang de *learning rate* (`results/sanity.json`)
- [x] U-Net petita a baixa resolució amb la mostra

**Fet quan** la U-Net supera les dues baselines a la validació.

### Fase 4. Entrenament complet (Colab o la teva GPU)

- [x] Reduir les fotos un sol cop i desar-les, per no repetir la descàrrega a cada sessió
- [x] Notebook prim: només crida el codi de `src/rovia`
- [x] Desar checkpoints a Drive, perquè Colab pot tallar la sessió
- [x] Experiments E1 a E6 de la secció 6. E7 i E8 eren extres i no s'han fet

**Fet quan** hi ha un model triat amb la validació i una taula de resultats.

### Fase 5. Avaluació i errors

- [x] Test d'experts, un sol cop, amb la partició neta
- [x] Extra: tornar a entrenar amb les fotos solapades. Infla 0,008, menys que l'atzar de repetir l'entrenament
- [x] Spirit i Opportunity: quant baixa en canviar de rover? La mitjana no baixa (0,680 contra 0,676)
- [x] Pitjors casos i confusions. La pitjor és roca gran amb roca mare
- [x] Incertesa: quan la xarxa dubta, s'equivoca més. Però també s'equivoca sense dubtar
- [x] Qualitat de les rutes (secció 7), amb la mesura corregida a `results/routes.json`

**Fet quan** podem dir en quines situacions no ens n'hem de refiar, amb exemples.

### Fase 6. Compressió i publicació

- [x] Comparar mida, latència i mIoU: 32 bits, pesos en 8 bits i tot en 8 bits. Publiquem la segona (4,3 MB)
- [x] Web definitiva (secció 8), provada en local
- [x] Subdomini [`rovia.carles.sh`](https://rovia.carles.sh), publicat el 24 de desembre. Cada canvi a `main` es publica sol
- [ ] Provar la web en un mòbil i en un altre portàtil

**Fet quan** la web funciona en un mòbil i en un portàtil que no siguin els teus.

### Fase 7. Presentació i portafoli

- [x] Diapositives amb notes (`docs/presentacio.pptx`) i demo gravada (`docs/demo.gif`)
- [ ] Assaig cronometrat
- [x] README amb GIF, resultats i com reproduir-ho
- [x] Fitxa del model (`docs/model-card.md`): dades, límits i usos no recomanats

**Fet quan** has assajat la presentació sencera dins del temps.

**Projecte mínim entregable:** fases 0 a 3, un entrenament complet, el test i la web amb aquell model. La resta suma, però no és imprescindible.

## 6. Experiments

| # | Experiment | Pregunta que respon | Prioritat |
|---|---|---|---|
| E1 | U-Net des de zero | Fins on arribem sense ajuda? | Imprescindible |
| E2 | U-Net amb encoder preentrenat, congelat o ajustat | Serveix ImageNet per a Mart? | Imprescindible |
| E3 | Pèrdua: normal, ponderada, Dice | Com tractem les classes rares? | Imprescindible |
| E4 | Resolució: 256 o 512 píxels | Perdem les roques petites? | Recomanable |
| E5 | SegFormer-B0 | Un transformer ho fa millor? | Recomanable |
| E6 | Optuna sobre el millor model | Quant hi guanyem? | Recomanable |
| E7 | Afegir unes quantes fotos d'un altre rover | Quantes en calen per adaptar-se? | Extra |
| E8 | Comparar els dubtes de la xarxa amb els desacords humans | Dubta on dubten les persones? | Extra |

Regles:

- **Triem amb la validació.** El test s'obre un sol cop, al final.
- **Mètrica principal: mIoU**, sempre amb l'IoU de cada classe. L'encert global enganya si una classe domina.
- **Cada experiment desa** configuració, llavor, corbes i resultat, també si surt malament. La rúbrica de la sessió 7 pregunta què no va funcionar.
- **No ens comparem directament amb els articles.** Fan servir particions i mètriques diferents.

## 7. Planificador de rutes

1. La màscara es converteix en un mapa de costos: sòl barat, roca mare una mica més car, sorra molt cara, roca gran prohibida.
2. Es fan créixer les roques per deixar marge a l'amplada del rover.
3. On la xarxa dubta, el cost puja.
4. A* busca el camí més barat des del centre de baix de la imatge fins al clic.

**Els costos els triem nosaltres.** S'han de documentar i es podran moure des de la web.

**Perspectiva.** Un píxel de dalt representa molts més metres que un de baix.

- Versió 1: el cost augmenta amb l'alçada a la imatge.
- Versió 2, si hi ha temps: projectar el terreny a vista d'ocell suposant que és pla.

**Com sabem si és bo.** Planifiquem amb la màscara de la xarxa i mirem, sobre l'etiqueta dels experts, quantes rutes trepitgen sorra o roca. Ho comparem amb anar en línia recta. Aquesta mètrica parla de la decisió, i no només dels píxels. Només compten els viatges en què anar recte és perillós i l'etiqueta diu que hi ha un camí net.

## 8. Web i desplegament

### Arquitectura

Tot s'executa al navegador de qui visita la web, sense servidor: pàgina estàtica en TypeScript, model en ONNX i planificador en un procés apart perquè la pàgina no es congeli.

- **Primer es veu una màscara precalculada**, i el model es carrega després. Si el model falla, la demo continua funcionant.
- **El model i la web només comparteixen un contracte:** mida d'entrada, normalització, classes i versió, en un fitxer JSON. Així es pot canviar el model sense tocar la web.
- **Prova clau:** la mateixa foto ha de donar la mateixa màscara a Python i al navegador.

### Allotjament

**Un Worker de Cloudflare només per a rovIA**, que serveix fitxers estàtics a `rovia.carles.sh` i no toca la web de `carles.sh`. Cloudflare recomana Workers en comptes de Pages per als projectes nous. Permet configurar les capçaleres que calen perquè el model faci servir diversos nuclis, i [cada fitxer pot fer 25 MiB com a màxim](https://developers.cloudflare.com/workers/platform/limits/). La configuració és a `web/cloudflare.config.ts`. **Publicada el 24 de desembre**, i connectada a GitHub: cada canvi a `main` es publica sol.

### Pantalles

La foto gran sempre és a la pantalla, i cada secció és una manera de mirar-la. A l'ordinador, cap secció fa scroll.

1. **Explora:** 12 fotos triades. Cliques, surt la ruta, i el rover que va fer la foto la recorre.
2. **Dubtes:** mapa d'incertesa, diferències amb els experts, i l'encert al costat de la seguretat.
3. **Errors:** la foto partida entre la xarxa i els experts, sense amagar els errors.
4. **Com funciona:** els quatre passos sobre la foto, i les dades, els límits i els crèdits.
5. **Resultats:** taula de models i què volen dir els números.

La galeria ha d'incloure errors, i ha de dir quines fotos són del test. Pujar una foto pròpia queda com a extra: amb una foto que no sigui de Mart, la xarxa respondria igualment.

### Objectius (per validar a la fase 1)

| Què | Objectiu |
|---|---|
| Pes inicial de la pàgina, sense el model | Menys de 2 MB |
| Pes del model | Menys de 10 MB |
| Temps per foto en un portàtil normal | Menys de 2 segons |
| Càlcul de la ruta | Sense espera perceptible |

## 9. Com ho mostrarem

### Presentació

El material de la sessió 7 parla de 8 minuts i 4 de preguntes. És provisional fins que surti l'enunciat.

| Temps | Contingut | Suport |
|---|---|---|
| 0:00 a 1:00 | Clic i ruta, sense explicar res; després, el problema | Web en directe |
| 1:00 a 2:15 | Dades i el solapament que vam trobar al test | Un mapa de llocs |
| 2:15 a 3:45 | Baselines, models i què no va funcionar | Una taula |
| 3:45 a 5:15 | Resultats, també amb altres rovers | Un gràfic |
| 5:15 a 6:30 | On falla i si la xarxa ho sap | Tres fotos |
| 6:30 a 7:30 | Mida, latència i on s'executaria | Web i una taula |
| 7:30 a 8:00 | Què faríem amb dues setmanes més | Una frase |

Portarem un vídeo de la demo per si falla la connexió.

### Portafoli

- La web, que s'ha d'entendre en deu segons sense llegir res
- El README en anglès, amb un GIF i la taula de resultats
- Una pàgina que expliqui el procés, incloent-hi el solapament del test i els errors

## 10. Riscos i pla B

| Risc | Senyal | Pla B |
|---|---|---|
| La xarxa ignora les roques grans | IoU de la classe gairebé zero | Pèrdua ponderada, més resolució, retalls amb roques |
| 4 GB de GPU no arriben | Error de memòria | Lots petits, 256 píxels o Colab |
| Colab talla la sessió | Entrenament perdut | Checkpoints a cada època i represa |
| El model va lent al navegador | Més de 2 segons | Encoder més petit, 8 bits, menys resolució |
| Els 8 bits espatllen el resultat | Baixa el mIoU | 16 bits o destil·lació |
| La ruta queda estranya per la perspectiva | Camins absurds a prop de l'horitzó | Limitar la distància màxima del clic |
| L'enunciat demana una altra cosa | Quan es publiqui | Fases 0 a 3 són reutilitzables |
| Ens falta temps | Fase 4 sense acabar | Entregar el projecte mínim |

## 11. Del curs i de fora del curs

| Del curs | Nou |
|---|---|
| Rutina d'entrenament, regularització i Optuna (S2) | Segmentació píxel a píxel i les seves mètriques |
| CNN, *transfer learning* i anàlisi d'errors (S3) | Partició per ubicació i canvi de domini |
| Transformers i models preentrenats (S5 i S6) | Incertesa i desacord entre persones |
| Quantització, destil·lació i ONNX (S7) | Rutes sobre la predicció i IA dins del navegador |

## 12. Llicències

- **AI4Mars:** Zenodo indica CC BY 4.0. Una còpia de Hugging Face diu CC0; seguim la més estricta i citem els autors.
- **Pesos preentrenats:** cal revisar la llicència de cadascun abans de publicar-lo, sobretot la de SegFormer.
- **Material del curs:** mai al repositori.
- **El nostre codi:** MIT.

## 13. Decisions

| Decisió | Estat |
|---|---|
| Projecte: copilot per a un rover de Mart | Decidit |
| Repositori públic `rovIA`, sense material del curs | Decidit |
| Entrenar en local; Colab, només si cal | Decidit |
| Web estàtica amb el model al navegador | Decidit |
| Idiomes de la web: anglès i català | Decidit |
| Llicència del codi: MIT | Decidit |
| Worker de Cloudflare a `rovia.carles.sh` | Publicat el 24 de desembre |
