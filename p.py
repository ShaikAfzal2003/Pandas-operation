import streamlit as st
import pandas as pd
import numpy as np

st.set_page_config(page_title="Pandas Operations", layout="wide")

st.title("Pandas Operations ")

@st.cache_data
def load_data():
    df = pd.read_csv(
        "adult 3.csv",
        on_bad_lines="skip",
        engine="python",
        comment="["
    )
    df = df.loc[:, ~df.columns.duplicated()].copy()
    return df

df = load_data()

tab_titles = [
    "Data Overview",
    "Create Objects & IO",
    "Selection",
    "Filtering",
    "Add/Update/Delete",
    "Sorting",
    "Missing & Duplicates",
    "Groupby & Aggregation",
    "Merge & Concat & Join",
    "Rename & Replace",
    "Apply & Map",
    "String Operations",
    "Date Operations",
    "Reshape & Pivot",
    "Window & Categorical",
    "Stats & Correlation",
    "Index & MultiIndex",
    "Query & Conditional",
    "Sample • Unique • Shuffle",
    "Clip • Value Counts • JSON"
]

(
    tab_overview,
    tab_create_io,
    tab_select,
    tab_filter,
    tab_aud,
    tab_sort,
    tab_missing_dup,
    tab_group,
    tab_merge,
    tab_rename_replace,
    tab_apply_map,
    tab_string,
    tab_date,
    tab_reshape,
    tab_window_cat,
    tab_stats,
    tab_index,
    tab_query_cond,
    tab_sample_unique,
    tab_clip_vc_json
) = st.tabs(tab_titles)

with tab_overview:
    st.header("Data Overview")
    st.dataframe(df)
    st.subheader("Shape")
    st.write(df.shape)
    st.subheader("Columns")
    st.write(list(df.columns))
    st.subheader("Data Types")
    st.write(df.dtypes)
    st.subheader("Describe (Numeric)")
    st.write(df.describe())
    st.subheader("Describe (All)")
    st.write(df.describe(include="all"))

with tab_create_io:
    st.header("Create Objects & IO")
    demo_series = pd.Series([1, 2, 3], index=["a", "b", "c"])
    st.write(demo_series)
    demo_df = pd.DataFrame({"A": [10, 20, 30], "B": [5, 6, 7]})
    st.dataframe(demo_df)
    csv_preview = df.to_csv(index=False)
    st.text(csv_preview[:300])
    json_preview = df.to_json(orient="records")
    st.text(json_preview[:300])

with tab_select:
    st.header("Selection")
    cols = st.multiselect("Select columns", list(df.columns))
    if cols:
        st.subheader("Selected Columns")
        st.dataframe(df[cols])
    start = st.number_input("Start index", 0, len(df) - 1, 0)
    end = st.number_input("End index (exclusive)", 1, len(df), min(10, len(df)))
    st.subheader("Row slice (iloc)")
    st.dataframe(df.iloc[int(start):int(end)])
    st.subheader("loc demo (first 5 rows, first 3 columns)")
    st.dataframe(df.loc[df.index[:5], df.columns[:3]])

with tab_filter:
    st.header("Filtering")
    filtered = df.copy()
    for col in df.select_dtypes(include=["object", "category"]).columns:
        uniq = df[col].dropna().unique()
        if 0 < len(uniq) <= 40:
            sel = st.multiselect(col, sorted(uniq), key=f"f_{col}")
            if sel:
                filtered = filtered[filtered[col].isin(sel)]
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if num_cols:
        ncol = st.selectbox("Numeric filter column", num_cols)
        mn, mx = float(df[ncol].min()), float(df[ncol].max())
        rng = st.slider("Range", mn, mx, (mn, mx))
        filtered = filtered[(filtered[ncol] >= rng[0]) & (filtered[ncol] <= rng[1])]
    st.subheader("Filtered Data")
    st.dataframe(filtered)
    st.write("Rows:", len(filtered))

with tab_aud:
    st.header("Add / Update / Delete")
    temp = df.copy()
    nc = df.select_dtypes(include=[np.number]).columns.tolist()
    if nc:
        c = st.selectbox("Numeric column for new column", nc)
        temp["double"] = temp[c] * 2
        st.subheader("Added column: double")
        st.dataframe(temp[[c, "double"]].head())
    if "education" in df.columns:
        temp["len_education"] = temp["education"].astype(str).str.len()
        st.subheader("Added column: len_education")
        st.dataframe(temp[["education", "len_education"]].head())
    st.subheader("Delete Column (preview)")
    delcol = st.selectbox("Select column to drop", list(df.columns))
    st.dataframe(df.drop(columns=[delcol]).head())
    st.subheader("Delete Row (preview)")
    ridx = st.number_input("Row index to drop", 0, len(df) - 1, 0)
    st.dataframe(df.drop(df.index[int(ridx)]).head())

with tab_sort:
    st.header("Sorting")
    scol = st.selectbox("Sort by column", list(df.columns))
    asc = st.radio("Order", ["Ascending", "Descending"]) == "Ascending"
    st.subheader("Sorted Data")
    st.dataframe(df.sort_values(by=scol, ascending=asc))
    st.subheader("Sorted by Index")
    st.dataframe(df.sort_index())

with tab_missing_dup:
    st.header("Missing & Duplicates")
    st.subheader("Missing Values Count")
    st.write(df.isnull().sum())
    act = st.radio("Missing value action", ["None", "Drop NaN", "Fill NaN with mean"])
    if act == "Drop NaN":
        st.subheader("After dropna")
        st.dataframe(df.dropna())
    elif act == "Fill NaN with mean":
        t = df.copy()
        for c in t.select_dtypes(include=[np.number]).columns:
            t[c] = t[c].fillna(t[c].mean())
        st.subheader("After fillna (mean for numeric)")
        st.dataframe(t)
    st.subheader("Duplicate Rows")
    st.dataframe(df[df.duplicated()])
    st.subheader("After Drop Duplicates")
    st.dataframe(df.drop_duplicates())

with tab_group:
    st.header("Groupby & Aggregation")
    gcols = st.multiselect("Group by columns", list(df.columns))
    ncols = df.select_dtypes(include=[np.number]).columns.tolist()
    if gcols and ncols:
        ac = st.selectbox("Numeric column to aggregate", ncols)
        fn = st.selectbox("Aggregation function", ["mean", "sum", "min", "max", "count"])
        grouped = df.groupby(gcols)[ac].agg(fn).reset_index()
        st.subheader("Groupby Result")
        st.dataframe(grouped)
        st.subheader("Multiple Aggregations")
        multi = df.groupby(gcols)[ac].agg(["min", "max", "mean", "count"]).reset_index()
        st.dataframe(multi)

with tab_merge:
    st.header("Merge, Concat & Join")
    st.subheader("Concat Rows")
    concat_rows = pd.concat([df.head(5), df.head(5)], ignore_index=True)
    st.dataframe(concat_rows)
    st.subheader("Concat Columns (renamed to avoid duplicates)")
    left = df.head(5).copy()
    right = df.head(5).copy()
    right.columns = [f"{c}_2" for c in right.columns]
    concat_cols = pd.concat([left, right], axis=1)
    st.dataframe(concat_cols)
    st.subheader("Merge Example")
    right_merge = None
    if "education" in df.columns:
        right_merge = df[["education"]].drop_duplicates()
        right_merge["tag"] = np.arange(len(right_merge))
        merged = pd.merge(df, right_merge, on="education", how="left")
        st.dataframe(merged.head())
    st.subheader("Join Example")
    if "education" in df.columns and right_merge is not None:
        left_j = df.set_index("education")
        right_j = right_merge.set_index("education")
        joined = left_j.join(right_j, rsuffix="_r")
        st.dataframe(joined.head())

with tab_rename_replace:
    st.header("Rename & Replace")
    c1 = df.columns[0]
    renamed = df.rename(columns={c1: c1 + "_new"})
    st.subheader("Renamed Column Preview")
    st.dataframe(renamed.head())
    oc = st.selectbox("Column to replace values in", list(df.columns))
    uniq = df[oc].dropna().unique().tolist()
    if uniq:
        ov = st.selectbox("Old value", uniq)
        nv = st.text_input("New value")
        rep = df.copy()
        if nv:
            rep[oc] = rep[oc].replace({ov: nv})
            st.subheader("After Replace")
            st.dataframe(rep[[oc]].head())

with tab_apply_map:
    st.header("Apply & Map")
    n2 = df.select_dtypes(include=[np.number]).columns.tolist()
    if n2:
        ca = st.selectbox("Numeric column for apply", n2)
        st.subheader("apply (x * 2)")
        st.write(df[ca].apply(lambda x: x * 2).head())
        st.subheader("DataFrame apply (column means)")
        st.write(df[n2].apply(np.mean))
    if "education" in df.columns:
        sample = df["education"].head(5)
        mp = {v: f"{v}_map" for v in sample}
        st.subheader("map on Series")
        st.write(sample.map(mp))
    if n2:
        sm = df[n2].head(5)
        st.subheader("applymap (square)")
        st.dataframe(sm.applymap(lambda x: x * x))

with tab_string:
    st.header("String Operations")
    oc = df.select_dtypes(include=["object", "category"]).columns.tolist()
    if oc:
        scol = st.selectbox("String column", oc)
        st.subheader("Uppercase")
        st.dataframe(df[[scol]].assign(upper=df[scol].astype(str).str.upper()).head())
        st.subheader("Lowercase")
        st.dataframe(df[[scol]].assign(lower=df[scol].astype(str).str.lower()).head())
        st.subheader("Length")
        st.dataframe(df[[scol]].assign(length=df[scol].astype(str).str.len()).head())
        sub = st.text_input("Substring to search")
        if sub:
            st.subheader("Contains result")
            st.dataframe(df[df[scol].astype(str).str.contains(sub, case=False, na=False)])
    else:
        st.write("No string columns available.")

with tab_date:
    st.header("Date Operations Demo")
    n = min(len(df), 50)
    if n > 0:
        d = pd.date_range("2023-01-01", periods=n, freq="D")
        t = df.head(n).copy()
        t["date"] = d
        t["year"] = t["date"].dt.year
        t["month"] = t["date"].dt.month
        t["day"] = t["date"].dt.day
        t["weekday"] = t["date"].dt.day_name()
        st.dataframe(t[["date", "year", "month", "day", "weekday"]].head(20))
    else:
        st.write("Dataset is empty.")

with tab_reshape:
    st.header("Reshape & Pivot")
    if len(df.columns) >= 3:
        idc = df.columns[0]
        var = df.columns[1:3]
        melt = pd.melt(df.head(20), id_vars=[idc], value_vars=list(var), var_name="variable", value_name="value")
        st.subheader("Melt Result")
        st.dataframe(melt)
    nc2 = df.select_dtypes(include=[np.number]).columns.tolist()
    if nc2 and len(df.columns) >= 3:
        idx = st.selectbox("Pivot index column", list(df.columns), key="pivot_idx")
        col = st.selectbox("Pivot columns column", list(df.columns), key="pivot_col")
        val = st.selectbox("Pivot values column (numeric)", nc2, key="pivot_val")
        if idx != col:
            try:
                pv = pd.pivot_table(df, values=val, index=idx, columns=col, aggfunc="mean")
                st.subheader("Pivot Table")
                st.dataframe(pv)
            except Exception as e:
                st.error(f"Pivot error: {e}")
        else:
            st.info("Index and columns must be different for pivot.")
    else:
        st.write("Not enough numeric/other columns for pivot demo.")

with tab_window_cat:
    st.header("Window & Categorical")
    ncw = df.select_dtypes(include=[np.number]).columns.tolist()
    if ncw:
        cw = st.selectbox("Numeric column for rolling", ncw)
        ws = st.slider("Window size", 2, min(10, len(df)), 3)
        st.subheader("Rolling Mean")
        st.write(df[cw].rolling(ws).mean().head(15))
        st.subheader("Expanding Sum")
        st.write(df[cw].expanding().sum().head(15))
    oc2 = df.select_dtypes(include=["object", "category"]).columns.tolist()
    if oc2:
        cc = st.selectbox("Column to convert to category", oc2)
        cat = df[cc].astype("category")
        st.subheader("Categories")
        st.write(cat.cat.categories)
        st.subheader("Codes")
        st.write(cat.cat.codes.head())
    else:
        st.write("No object columns for categorical demo.")

with tab_stats:
    st.header("Statistics & Correlation")
    num = df.select_dtypes(include=[np.number])
    if not num.empty:
        st.subheader("Describe")
        st.dataframe(num.describe())
        st.subheader("Mean")
        st.write(num.mean())
        st.subheader("Standard Deviation")
        st.write(num.std())
        st.subheader("Correlation Matrix")
        st.dataframe(num.corr())
        st.subheader("Covariance Matrix")
        st.dataframe(num.cov())
    else:
        st.write("No numeric columns.")

with tab_index:
    st.header("Index & MultiIndex")
    st.subheader("Current Index")
    st.write(df.index)
    st.subheader("Reset Index")
    st.dataframe(df.reset_index(drop=True).head())
    if "education" in df.columns:
        st.subheader("Set 'education' as index")
        idxdf = df.set_index("education")
        st.dataframe(idxdf.head())
        st.subheader("Sorted by index")
        st.dataframe(idxdf.sort_index().head())
    oc3 = df.select_dtypes(include=["object", "category"]).columns.tolist()
    if len(oc3) >= 2:
        st.subheader("MultiIndex Demo")
        midf = df.set_index([oc3[0], oc3[1]])
        st.dataframe(midf.head())
        key = midf.index.get_level_values(0)[0]
        st.subheader("Access by first level value")
        st.dataframe(midf.loc[key].head())
    else:
        st.write("Not enough categorical columns for MultiIndex demo.")

with tab_query_cond:
    st.header("Query & Conditional")
    numq = df.select_dtypes(include=[np.number]).columns.tolist()
    if numq:
        qc = st.selectbox("Column for conditional flag", numq)
        thr = df[qc].mean()
        tmp = df.copy()
        tmp["flag"] = np.where(tmp[qc] >= thr, "high", "low")
        st.subheader("Conditional Column")
        st.dataframe(tmp[[qc, "flag"]].head())
    q = st.text_input("Enter pandas query expression")
    if q:
        try:
            res = df.query(q)
            st.subheader("Query Result")
            st.dataframe(res)
            st.write("Rows:", len(res))
        except Exception as e:
            st.error(f"Invalid query: {e}")

with tab_sample_unique:
    st.header("Sample • Unique • Shuffle")
    if len(df) > 0:
        ns = st.slider("Sample n", 1, min(len(df), 50), 5)
        st.subheader("Sample n rows")
        st.dataframe(df.sample(n=ns))
        fs = st.slider("Sample fraction", 0.01, 1.0, 0.1)
        st.subheader("Sample fraction rows")
        st.dataframe(df.sample(frac=fs).head(20))
    cu = st.selectbox("Column for unique values", list(df.columns))
    st.subheader("Unique values (first 50)")
    st.write(df[cu].unique()[:50])
    st.subheader("Number of unique values")
    st.write(df[cu].nunique())
    st.subheader("Shuffled Data")
    st.dataframe(df.sample(frac=1).reset_index(drop=True).head(20))

with tab_clip_vc_json:
    st.header("Clip • Value Counts • JSON")
    numc = df.select_dtypes(include=[np.number]).columns.tolist()
    if numc:
        cl = st.selectbox("Column for clip", numc)
        mn, mx = float(df[cl].min()), float(df[cl].max())
        lo = st.number_input("Lower bound", mn, mx, mn)
        hi = st.number_input("Upper bound", mn, mx, mx)
        st.subheader("Clipped Series")
        st.write(df[cl].clip(lo, hi).head())
    occ = df.select_dtypes(include=["object", "category"]).columns.tolist()
    if occ:
        vc = st.selectbox("Column for value_counts", occ)
        st.subheader("Value Counts")
        st.write(df[vc].value_counts())
        st.subheader("Normalized Value Counts")
        st.write(df[vc].value_counts(normalize=True))
    js = df.to_json(orient="records")
    st.subheader("JSON Preview (first 300 chars)")
    st.text(js[:300])