"""
Evaluacion comparativa de los dos modelos sobre el mismo set de test
(el test del dataset unido, verificado sin fugas).
Uso: python evaluar_modelos.py
"""
from pathlib import Path
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent

MODELOS = [
    ("UNIDO",    BASE_DIR / "models" / "best_unido.pt"),
    ("REDUCIDO", BASE_DIR / "models" / "best_reducido.pt"),
]
data_comun = BASE_DIR / "dataset_unido" / "data.yaml"

def evaluar():
    resultados = []
    for nombre, ruta in MODELOS:
        print(f"\n===== Evaluando {nombre} =====")
        m = YOLO(str(ruta))
        met = m.val(data=str(data_comun), split="test", verbose=False)
        resultados.append((nombre, met.box.map50, met.box.map, met.box.mp, met.box.mr))
    imprimir_tabla(resultados)

def imprimir_tabla(resultados):
    print("\n" + "=" * 58)
    print(" COMPARACION (test comun: dataset_unido/test, 125 imgs)")
    print("=" * 58)
    print(f"{'Modelo':<12}{'mAP50':>10}{'mAP50-95':>12}{'Precision':>12}{'Recall':>10}")
    print("-" * 58)
    for nombre, map50, map5095, p, r in resultados:
        print(f"{nombre:<12}{map50:>10.4f}{map5095:>12.4f}{p:>12.4f}{r:>10.4f}")
    print("=" * 58)
    mejor = max(resultados, key=lambda x: x[2])   # por mAP50-95
    print(f"\n>> Mejor modelo (por mAP50-95): {mejor[0]} ({mejor[2]:.4f})")

if __name__ == "__main__":
    evaluar()