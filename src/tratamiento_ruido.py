import pandas as pd
def comparar_distribuciones_clase(y_original, listas_resampled, nombres_metodos):
    """
    Compares class distributions between the original set and multiple sampling methods.

    Args:
        y_original: Original Series or array (train_y).
        listas_resampled: List of Series/arrays (e.g. [y_tomek, y_oss]).
        nombres_metodos: List of method name strings (e.g. ["Tomek", "OSS"]).
    """
    # 1. Create structure to store results
    resumen_list = []

    # 2. Process the original first
    def obtener_stats(y, nombre):
        conteo = pd.Series(y).value_counts().sort_index()
        porcentaje = (pd.Series(y).value_counts(normalize=True) * 100).sort_index()
        return {
            'Method': nombre,
            'Total Rows': len(y),
            'Removed': len(y_original) - len(y),
            'Class 0 (%)': f"{porcentaje.get(0, 0):.3f}%",
            'Class 1 (%)': f"{porcentaje.get(1, 0):.3f}%",
            'Class 0 (n)': conteo.get(0, 0),
            'Class 1 (n)': conteo.get(1, 0)
        }

    # Add original
    resumen_list.append(obtener_stats(y_original, "ORIGINAL"))

    # Add each resampled method
    for y_res, nombre in zip(listas_resampled, nombres_metodos):
        resumen_list.append(obtener_stats(y_res, nombre))

    # 3. Create final DataFrame
    df_comparativa = pd.DataFrame(resumen_list)

    print("\n" + "="*80)
    print(" BALANCING & CLEANING COMPARISON")
    print("="*80)
    print(df_comparativa.to_string(index=False))
    print("="*80)
