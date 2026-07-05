import streamlit as st
import pandas as pd
import pickle
import plotly.express as px

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# KONFIGURASI HALAMAN
st.set_page_config(
    page_title="CineMatch - Sistem Rekomendasi Film",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CUSTOM CSS - biar gak keliatan template default
st.markdown("""
    <style>
    .main-header {
        font-size: 42px;
        font-weight: 700;
        background: linear-gradient(90deg, #ff4b6e, #ff8fa3, #ffb3c6);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0px;
    }
    .sub-header {
        font-size: 16px;
        color: #888;
        margin-bottom: 30px;
    }
    div[data-testid="stMetric"] {
        background: linear-gradient(135deg, rgba(255, 75, 110, 0.08), rgba(255, 143, 163, 0.08));
        border: 1px solid rgba(255, 75, 110, 0.25);
        padding: 15px;
        border-radius: 10px;
    }
    .stButton>button {
        background: linear-gradient(90deg, #ff4b6e, #ff8fa3);
        color: white;
        border-radius: 8px;
        border: none;
        padding: 10px 24px;
        font-weight: 600;
    }
    .stButton>button:hover {
        background: linear-gradient(90deg, #e6395a, #ff7091);
        color: white;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px 8px 0 0;
        padding: 10px 20px;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(90deg, rgba(255, 75, 110, 0.15), rgba(255, 143, 163, 0.15));
        color: #ff4b6e;
    }
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, rgba(255, 75, 110, 0.04), rgba(255, 179, 198, 0.04));
    }
    </style>
""", unsafe_allow_html=True)

# LOAD MODEL & DATA
@st.cache_resource
def load_semua_model():
    with open('model/model_svd.pkl', 'rb') as f:
        model_svd = pickle.load(f)
    with open('model/movies_clean.pkl', 'rb') as f:
        movies = pickle.load(f)
    with open('model/indices.pkl', 'rb') as f:
        indices = pickle.load(f)
    with open('model/ratings_clean.pkl', 'rb') as f:
        ratings = pickle.load(f)

    # hitung ulang cosine similarity dari genre (cepat, tidak perlu file besar)
    tfidf = TfidfVectorizer()
    tfidf_matrix = tfidf.fit_transform(movies['genres_clean'])
    cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

    return cosine_sim, model_svd, movies, indices, ratings

cosine_sim, model_svd, movies, indices, ratings = load_semua_model()

# FUNGSI CONTENT-BASED FILTERING
def rekomendasi_content_based(judul_film, top_n=10):
    if judul_film not in indices:
        return None
    idx = indices[judul_film]
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = sim_scores[1:top_n+1]
    movie_indices = [i[0] for i in sim_scores]
    hasil = movies.iloc[movie_indices][['title', 'genres']].copy()
    hasil['similarity_score'] = [i[1] for i in sim_scores]
    return hasil.reset_index(drop=True)

# FUNGSI COLLABORATIVE FILTERING
def rekomendasi_collaborative(user_id, top_n=10):
    semua_movie = movies['movieId'].unique()
    sudah_dirating = ratings[ratings['userId'] == user_id]['movieId'].unique()
    belum_dirating = [m for m in semua_movie if m not in sudah_dirating]
    prediksi = [(m, model_svd.predict(user_id, m).est) for m in belum_dirating]
    prediksi = sorted(prediksi, key=lambda x: x[1], reverse=True)[:top_n]
    movie_ids = [p[0] for p in prediksi]
    scores = [p[1] for p in prediksi]
    hasil = movies[movies['movieId'].isin(movie_ids)][['movieId', 'title', 'genres']].copy()
    hasil = hasil.set_index('movieId').loc[movie_ids].reset_index()
    hasil['predicted_rating'] = scores
    return hasil

# FUNGSI HYBRID
def rekomendasi_hybrid(user_id, judul_film, top_n=10, alpha=0.5):
    if judul_film not in indices:
        return None
    idx = indices[judul_film]
    content_scores = list(enumerate(cosine_sim[idx]))
    content_df = pd.DataFrame(content_scores, columns=['index', 'content_score'])
    content_df['movieId'] = movies.iloc[content_df['index']]['movieId'].values

    sudah_dirating = ratings[ratings['userId'] == user_id]['movieId'].unique()
    kandidat = content_df[~content_df['movieId'].isin(sudah_dirating)].copy()

    kandidat['collab_score'] = kandidat['movieId'].apply(
        lambda m: model_svd.predict(user_id, m).est
    )
    kandidat['collab_score_norm'] = kandidat['collab_score'] / 5.0
    kandidat['hybrid_score'] = (alpha * kandidat['collab_score_norm']) + ((1 - alpha) * kandidat['content_score'])
    kandidat = kandidat.sort_values('hybrid_score', ascending=False).head(top_n)

    hasil = movies[movies['movieId'].isin(kandidat['movieId'])][['movieId', 'title', 'genres']].copy()
    hasil = hasil.merge(kandidat[['movieId', 'content_score', 'collab_score', 'hybrid_score']], on='movieId')
    hasil = hasil.sort_values('hybrid_score', ascending=False).reset_index(drop=True)
    return hasil

# HEADER
st.markdown('<p class="main-header">🎬 CineMatch</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Sistem Rekomendasi Film berbasis Content-Based, Collaborative Filtering, dan Hybrid — dataset MovieLens</p>', unsafe_allow_html=True)

# METRIC RINGKASAN DATASET (bagian atas, biar keliatan "dashboard")
col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Film", f"{movies['movieId'].nunique():,}")
col2.metric("Total User", f"{ratings['userId'].nunique():,}")
col3.metric("Total Rating", f"{len(ratings):,}")
col4.metric("Rata-rata Rating", f"{ratings['rating'].mean():.2f} ⭐")

st.markdown("---")

# SIDEBAR
st.sidebar.image("https://img.icons8.com/fluency/96/movie-projector.png", width=60)
st.sidebar.header("Pengaturan")
metode = st.sidebar.radio(
    "Pilih Metode Rekomendasi",
    ["Content-Based", "Collaborative Filtering", "Hybrid"]
)
top_n = st.sidebar.slider("Jumlah Rekomendasi", min_value=5, max_value=20, value=10)

daftar_judul = sorted(movies['title'].unique())
daftar_user = sorted(ratings['userId'].unique())

tab1, tab2, tab3 = st.tabs(["🎯 Rekomendasi", "📊 Visualisasi Data", "📁 Upload CSV"])

# TAB 1 - REKOMENDASI
with tab1:
    if metode == "Content-Based":
        st.subheader("Content-Based Filtering")
        st.caption("Rekomendasi berdasarkan kemiripan genre film")

        judul_pilihan = st.selectbox("Pilih film yang kamu suka:", daftar_judul)

        if st.button("Cari Rekomendasi", key="btn_content"):
            hasil = rekomendasi_content_based(judul_pilihan, top_n)
            if hasil is not None:
                st.write(f"Rekomendasi film mirip dengan **{judul_pilihan}**:")
                st.dataframe(hasil, use_container_width=True)

                # visualisasi interaktif skor similarity
                fig = px.bar(
                    hasil.sort_values('similarity_score'),
                    x='similarity_score', y='title', orientation='h',
                    title='Skor Kemiripan Film',
                    color='similarity_score', color_continuous_scale=['#ffb3c6', '#ff4b6e']
                )
                fig.update_layout(yaxis_title="", xaxis_title="Similarity Score", height=400)
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.error("Film tidak ditemukan dalam dataset")

    elif metode == "Collaborative Filtering":
        st.subheader("Collaborative Filtering (SVD)")
        st.caption("Rekomendasi berdasarkan pola rating dari user lain yang mirip")

        user_pilihan = st.selectbox("Pilih User ID:", daftar_user)

        if st.button("Cari Rekomendasi", key="btn_collab"):
            hasil = rekomendasi_collaborative(user_pilihan, top_n)
            st.write(f"Rekomendasi film untuk **User {user_pilihan}**:")
            st.dataframe(hasil, use_container_width=True)

            fig = px.bar(
                hasil.sort_values('predicted_rating'),
                x='predicted_rating', y='title', orientation='h',
                title='Prediksi Rating Film',
                color='predicted_rating', color_continuous_scale=['#ffb3c6', '#e6395a']
            )
            fig.update_layout(yaxis_title="", xaxis_title="Predicted Rating", height=400)
            st.plotly_chart(fig, use_container_width=True)

    else:  # Hybrid
        st.subheader("Hybrid Recommendation")
        st.caption("Gabungan Content-Based dan Collaborative Filtering")

        colA, colB = st.columns(2)
        with colA:
            user_pilihan = st.selectbox("Pilih User ID:", daftar_user)
        with colB:
            judul_pilihan = st.selectbox("Pilih film referensi:", daftar_judul)

        alpha = st.slider(
            "Bobot Collaborative Filtering (alpha)",
            min_value=0.0, max_value=1.0, value=0.5, step=0.1,
            help="0 = murni content-based, 1 = murni collaborative filtering"
        )

        if st.button("Cari Rekomendasi", key="btn_hybrid"):
            hasil = rekomendasi_hybrid(user_pilihan, judul_pilihan, top_n, alpha)
            if hasil is not None:
                st.write(f"Rekomendasi hybrid untuk **User {user_pilihan}** yang menyukai **{judul_pilihan}**:")
                st.dataframe(hasil, use_container_width=True)

                fig = px.scatter(
                    hasil, x='content_score', y='collab_score',
                    size='hybrid_score', color='hybrid_score',
                    hover_name='title', color_continuous_scale=['#ff8fa3', '#ff4b6e', '#a3193a'],
                    title='Perbandingan Content Score vs Collaborative Score'
                )
                fig.update_layout(height=450)
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.error("Film tidak ditemukan dalam dataset")

# TAB 2 - VISUALISASI DATA
with tab2:
    st.subheader("Eksplorasi Dataset")

    colX, colY = st.columns(2)

    with colX:
        # distribusi rating - interaktif
        rating_dist = ratings['rating'].value_counts().sort_index().reset_index()
        rating_dist.columns = ['rating', 'jumlah']
        fig1 = px.bar(rating_dist, x='rating', y='jumlah',
                title='Distribusi Rating', color='jumlah',
                color_continuous_scale=['#ffb3c6', '#ff4b6e'])
        st.plotly_chart(fig1, use_container_width=True)

    with colY:
        # top genre - interaktif
        genre_list = movies['genres'].str.split('|').explode()
        genre_count = genre_list.value_counts().head(10).reset_index()
        genre_count.columns = ['genre', 'jumlah']
        fig2 = px.pie(genre_count, names='genre', values='jumlah',
                title='Proporsi 10 Genre Terbanyak', hole=0.4,
                color_discrete_sequence=['#ff4b6e', '#ff6b81', '#ff8fa3', '#ffb3c6', '#ffd6de',
                                        '#e6395a', '#c22a47', '#ff9baf', '#ff7a95', '#d94867'])
        st.plotly_chart(fig2, use_container_width=True)

    # film paling populer - interaktif, full width
    rating_count = ratings.groupby('movieId').size().reset_index(name='jumlah_rating')
    rating_avg = ratings.groupby('movieId')['rating'].mean().reset_index(name='rata_rata_rating')
    movie_stats = movies.merge(rating_count, on='movieId').merge(rating_avg, on='movieId')
    top_populer = movie_stats.sort_values('jumlah_rating', ascending=False).head(15)

    fig3 = px.scatter(
        top_populer, x='jumlah_rating', y='rata_rata_rating',
        size='jumlah_rating', color='rata_rata_rating',
        hover_name='title', color_continuous_scale=['#ffb3c6', '#ff4b6e', '#a3193a'],
        title='Film Terpopuler: Jumlah Rating vs Rata-rata Rating'
    )
    st.plotly_chart(fig3, use_container_width=True)

# TAB 3 - UPLOAD CSV
with tab3:
    st.subheader("Upload Data Rating Sendiri")
    st.caption("Upload file CSV berisi kolom userId, movieId, rating untuk dianalisis atau digabung sementara ke sistem")

    uploaded_file = st.file_uploader("Pilih file CSV", type=["csv"])

    if uploaded_file is not None:
        try:
            df_upload = pd.read_csv(uploaded_file)
            st.success(f"File berhasil diupload: {uploaded_file.name}")

            st.write("Preview data:")
            st.dataframe(df_upload.head(10), use_container_width=True)

            st.write(f"Jumlah baris: **{len(df_upload)}** | Jumlah kolom: **{len(df_upload.columns)}**")

            kolom_wajib = {'userId', 'movieId', 'rating'}
            if kolom_wajib.issubset(df_upload.columns):
                st.info("Format kolom sesuai (userId, movieId, rating) — data siap digunakan untuk analisis tambahan")

                fig_upload = px.histogram(
                    df_upload, x='rating', nbins=10,
                    title='Distribusi Rating dari File yang Diupload',
                    color_discrete_sequence=['#ff4b6e']
                )
                st.plotly_chart(fig_upload, use_container_width=True)
            else:
                st.warning(f"File tidak memiliki kolom {kolom_wajib}. Kolom yang tersedia: {list(df_upload.columns)}")

        except Exception as e:
            st.error(f"Gagal membaca file: {e}")
    else:
        st.info("Belum ada file yang diupload")

# FOOTER
st.markdown("---")
st.caption("Dataset: MovieLens Latest Small (grouplens.org) | Tugas Akhir Machine Learning | CineMatch © 2026")