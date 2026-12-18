import io
from pathlib import Path
import warnings
import streamlit as st
from PIL import Image,UnidentifiedImageError
from inference import LABELS,load_model,predict

st.set_page_config(page_title='TrashNet — Klasifikasi Sampah',page_icon='♻️')
st.title('♻️ Klasifikasi Sampah TrashNet')
st.write('Unggah satu foto objek sampah untuk mengenali kategori materialnya.')
NAMES={'glass':'Kaca','paper':'Kertas','cardboard':'Kardus','plastic':'Plastik','metal':'Logam','trash':'Sampah lainnya'}

@st.cache_resource
def get_model():
    return load_model(Path(__file__).parent/'model.pt')

upload=st.file_uploader('Pilih gambar JPG atau PNG',type=['jpg','jpeg','png'])
st.caption('Maksimal 10 MB dan 20 megapiksel. Gunakan foto satu objek dengan latar yang jelas.')
if upload is not None:
    try:
        if upload.size>10*1024*1024:raise ValueError('Ukuran gambar melebihi 10 MB.')
        with warnings.catch_warnings():
            warnings.simplefilter('error',Image.DecompressionBombWarning)
            image=Image.open(io.BytesIO(upload.getvalue()))
            if image.format not in ('JPEG','PNG'):raise ValueError('Berkas harus berupa gambar JPG atau PNG.')
            if image.width*image.height>20_000_000:raise ValueError('Resolusi gambar melebihi 20 megapiksel.')
            image.load()
        st.image(image,caption='Gambar yang diunggah')
        if st.button('Klasifikasikan',type='primary'):
            with st.spinner('Menganalisis gambar…'):
                label,scores=predict(get_model(),image)
            st.success(f'Hasil prediksi: {NAMES[label]} ({label})')
            st.bar_chart({'Kategori':[NAMES[k] for k in LABELS],'Skor':scores},x='Kategori',y='Skor')
            st.caption('Skor model belum dikalibrasi sebagai peluang kebenaran. Model selalu memilih salah satu dari enam kelas dan belum diuji untuk semua kondisi foto lapangan.')
    except (ValueError,UnidentifiedImageError,OSError,Image.DecompressionBombError,Image.DecompressionBombWarning) as error:
        st.error(str(error))
st.divider()
st.caption('Model: ResNet50 · S2 · seed 43. Hasil uji dataset: accuracy 93,37% dan macro-F1 0,9071. Gambar diproses dalam sesi aplikasi tanpa sengaja disimpan ke berkas oleh kode ini.')
