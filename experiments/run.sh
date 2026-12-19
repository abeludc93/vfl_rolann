#!/usr/bin/env bash
exp=${1:?"Uso: run.sh NOMBRE_EXP [N_EJECUCIONES] [RND_COLS]"}
tot=${2:-3}
rnd=${3:-0}
ini=$SECONDS
for ((i=1; i<=tot; i++)); do
	start=$SECONDS
	echo "[$(date)] Ejecutando ${exp}: iter ${i}/${tot} ..."
	python -u "${exp}.py" --seed "$i" --rnd_cols "$rnd" > "${exp}_${i}_${rnd}.log" 2>&1 || exit $?
	end=$((SECONDS - start))
	echo "[$(date)] Iteración ${i}/${tot} finalizada (${end} s)"
done
elapsed=$((SECONDS - ini))
echo "--------"
echo "Experimento ${exp} finalizado."
echo "Tiempo total: ${elapsed} s"
