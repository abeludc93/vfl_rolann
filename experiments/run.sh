#!/usr/bin/env bash
exp=${1:?"Uso: run NOMBRE_EXP [N_EJECUCIONES]"}
tot=${2:-3}
for ((i=1; i<=tot; i++)); do
	python -u "${exp}.py" --seed "$i" > "${exp}_${i}.log" 2>&1 || exit $?
done

