copy tessdata\spa_palm.traineddata tessdatat
copy static\output\t_resultado.txt tessdatat
del static\ground-truth\.
del static\output\.
del static\traineddata_parts\.

del tessdata\spa_palm.traineddata
echo cambiar de nombre a **tessdatat\spa_palm.traineddata**