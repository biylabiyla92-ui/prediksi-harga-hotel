
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from datetime import date
from pathlib import Path

# 1. KONFIGURASI APLIKASI
st.set_page_config(
    page_title="Hotel ADR Prediction",
    page_icon="🏨",
    layout="wide"
)

st.title("Hotel ADR Prediction")
st.caption("Hotel Price Prediction and Market Insights")

# 2. LOAD MODEL
@st.cache_resource
def load_model():
    paket = joblib.load("model_adr_hotel.joblib")
    return paket["model"], paket["preprocessor"]

try:
    model, preprocessor = load_model()
except Exception as e:
    st.error("Model gagal dimuat. Pastikan file model berada dalam folder yang sama dengan app.py.")
    st.code(str(e))
    st.stop()

# Mengambil kategori dari encoder hasil training
cat_transformer = preprocessor.named_transformers_["cat"]

cat_cols = list(preprocessor.transformers_[1][2])

cat_categories = dict(
    zip(cat_cols, cat_transformer.categories_)
)

def pilihan_kategori(nama_fitur):
    return [str(x) for x in cat_categories[nama_fitur]]

# 3. SIDEBAR MENU
menu = st.sidebar.radio(
    "Menu Utama",
    ["ADR Prediction", "Market Insights"]
)

# 4. ADR PREDICTION
if menu == "ADR Prediction":

    st.subheader("Prediksi Harga Kamar Hotel")
    st.write(
        "Masukkan informasi pemesanan untuk mendapatkan estimasi "
        "Average Daily Rate (ADR)."
    )

    with st.form("form_prediction"):

        st.markdown("### Informasi Pemesanan")

        col1, col2, col3 = st.columns(3)

        with col1:
            hotel = st.selectbox(
                "Jenis Hotel",
                pilihan_kategori("hotel")
            )

            meal = st.selectbox(
                "Paket Makanan",
                pilihan_kategori("meal")
            )

            market_segment = st.selectbox(
                "Market Segment",
                pilihan_kategori("market_segment")
            )

            distribution_channel = st.selectbox(
                "Distribution Channel",
                pilihan_kategori("distribution_channel")
            )

        with col2:
            deposit_type = st.selectbox(
                "Deposit Type",
                pilihan_kategori("deposit_type")
            )

            customer_type = st.selectbox(
                "Customer Type",
                pilihan_kategori("customer_type")
            )

            reserved_room_type = st.selectbox(
                "Reserved Room Type",
                pilihan_kategori("reserved_room_type")
            )

            country_group = st.selectbox(
                "Country Group",
                pilihan_kategori("country_group")
            )

        with col3:
            agent_group = st.selectbox(
                "Agent Group",
                pilihan_kategori("agent_group")
            )

            assigned_room_type = st.selectbox(
                "Assigned Room Type",
                pilihan_kategori("reserved_room_type")
            )

            arrival_date = st.date_input(
                "Tanggal Kedatangan",
                value=date(2026, 7, 15)
            )

            arrival_date_week_number = st.number_input(
                "Minggu Kedatangan",
                min_value=1,
                max_value=53,
                value=29
            )

        st.markdown("### Durasi Menginap dan Jumlah Tamu")

        col4, col5, col6 = st.columns(3)

        with col4:
            lead_time = st.number_input(
                "Lead Time (hari)",
                min_value=0,
                max_value=1000,
                value=30
            )

            weekend_nights = st.number_input(
                "Malam Akhir Pekan",
                min_value=0,
                max_value=30,
                value=1
            )

        with col5:
            weekday_nights = st.number_input(
                "Malam Hari Kerja",
                min_value=0,
                max_value=60,
                value=2
            )

            adults = st.number_input(
                "Jumlah Dewasa",
                min_value=0,
                max_value=20,
                value=2
            )

        with col6:
            children = st.number_input(
                "Jumlah Anak",
                min_value=0,
                max_value=10,
                value=0
            )

            babies = st.number_input(
                "Jumlah Bayi",
                min_value=0,
                max_value=10,
                value=0
            )

        st.markdown("### Riwayat Pemesanan dan Fasilitas")

        col7, col8, col9 = st.columns(3)

        with col7:
            is_repeated_guest = st.selectbox(
                "Pelanggan Berulang",
                [0, 1],
                format_func=lambda x: "Ya" if x == 1 else "Tidak"
            )

            previous_cancellations = st.number_input(
                "Pembatalan Sebelumnya",
                min_value=0,
                max_value=100,
                value=0
            )

            previous_bookings_not_canceled = st.number_input(
                "Pemesanan Sebelumnya yang Tidak Batal",
                min_value=0,
                max_value=100,
                value=0
            )

        with col8:
            booking_changes = st.number_input(
                "Perubahan Pemesanan",
                min_value=0,
                max_value=100,
                value=0
            )

            days_in_waiting_list = st.number_input(
                "Hari dalam Waiting List",
                min_value=0,
                max_value=365,
                value=0
            )

            required_car_parking_spaces = st.number_input(
                "Kebutuhan Parkir",
                min_value=0,
                max_value=10,
                value=0
            )

        with col9:
            total_of_special_requests = st.number_input(
                "Permintaan Khusus",
                min_value=0,
                max_value=10,
                value=0
            )

        submitted = st.form_submit_button(
            "Prediksi ADR",
            type="primary",
            use_container_width=True
        )

    # 5. FEATURE ENGINEERING DAN PREDIKSI
    if submitted:

        total_nights = weekend_nights + weekday_nights
        total_guests = adults + children + babies

        if total_nights <= 0:
            st.error("Total malam menginap harus lebih dari 0.")

        elif total_guests <= 0:
            st.error("Jumlah tamu harus minimal 1 orang.")

        else:
            month_num = arrival_date.month

            arrival_dayofweek = arrival_date.weekday()

            season = (
                "Winter" if month_num in [12, 1, 2]
                else "Spring" if month_num in [3, 4, 5]
                else "Summer" if month_num in [6, 7, 8]
                else "Autumn"
            )

            lead_time_group = pd.cut(
                pd.Series([lead_time]),
                bins=[-1, 7, 30, 90, 180, 365, 1000],
                labels=[
                    "<=1 minggu",
                    "<=1 bulan",
                    "<=3 bulan",
                    "<=6 bulan",
                    "<=1 tahun",
                    ">1 tahun"
                ]
            ).iloc[0]

            data_baru = pd.DataFrame([{

                "arrival_date_week_number": arrival_date_week_number,
                "is_repeated_guest": is_repeated_guest,
                "previous_cancellations": previous_cancellations,
                "previous_bookings_not_canceled": previous_bookings_not_canceled,
                "booking_changes": booking_changes,
                "days_in_waiting_list": days_in_waiting_list,
                "required_car_parking_spaces": required_car_parking_spaces,
                "total_of_special_requests": total_of_special_requests,

                "arrival_month_num": month_num,
                "total_nights": total_nights,
                "total_guests": total_guests,
                "is_family": int((children + babies) > 0),
                "weekend_ratio": weekend_nights / total_nights,
                "arrival_dayofweek": arrival_dayofweek,
                "arrival_is_weekend": int(arrival_dayofweek in [4, 5]),
                "is_peak_season": int(month_num in [7, 8]),
                "month_sin": np.sin(2 * np.pi * month_num / 12),
                "month_cos": np.cos(2 * np.pi * month_num / 12),
                "lead_time_log": np.log1p(lead_time),
                "room_type_changed": int(
                    reserved_room_type != assigned_room_type
                ),
                "has_booking_changes": int(booking_changes > 0),
                "has_agent": int(agent_group != "Other"),
                "has_company": 0,
                "has_prior_cancel": int(previous_cancellations > 0),
                "has_special_request": int(total_of_special_requests > 0),
                "has_parking": int(required_car_parking_spaces > 0),
                "was_waitlisted": int(days_in_waiting_list > 0),

                "hotel": hotel,
                "meal": meal,
                "market_segment": market_segment,
                "distribution_channel": distribution_channel,
                "reserved_room_type": reserved_room_type,
                "deposit_type": deposit_type,
                "customer_type": customer_type,
                "season": season,
                "lead_time_group": lead_time_group,
                "country_group": country_group,
                "agent_group": agent_group

            }])

            # Mengikuti urutan fitur saat training
            data_baru = data_baru.reindex(
                columns=preprocessor.feature_names_in_
            )

            try:
                data_processed = preprocessor.transform(data_baru)

                hasil_log = model.predict(data_processed)

                # Mengembalikan transformasi log1p
                hasil_prediksi = np.expm1(hasil_log)[0]

                st.success("Prediksi berhasil dilakukan!")

                st.markdown("### Hasil Prediksi")

                st.metric(
                    label="Estimasi Harga Kamar per Malam (ADR)",
                    value=f"{hasil_prediksi:,.2f}"
                )

                st.caption(
                    "Hasil merupakan estimasi ADR berdasarkan pola data "
                    "pemesanan pada dataset training."
                )

                with st.expander("Lihat Detail Input Prediksi"):
                    st.dataframe(
                        data_baru.T.rename(columns={0: "Nilai"}),
                        use_container_width=True
                    )

            except Exception as e:
                st.error("Terjadi kesalahan saat melakukan prediksi.")
                st.code(str(e))

# 6. MARKET INSIGHTS
elif menu == "Market Insights":

    st.subheader("Market Insights")
    st.write(
        "Analisis karakteristik pasar hotel berdasarkan dataset "
        "Hotel Booking Demand."
    )

    # Dataset dibaca otomatis dari folder yang sama dengan app.py.
    # Letakkan file hotel_bookings.csv di folder aplikasi.
    dataset_path = Path(__file__).resolve().parent / "hotel_bookings.csv"

    try:
        if not dataset_path.exists():
            st.error(
                "Dataset hotel_bookings.csv tidak ditemukan. "
                "Pastikan file tersebut berada di folder yang sama dengan app.py."
            )
            st.stop()

        try:
            df = pd.read_csv(dataset_path)
        except UnicodeDecodeError:
            df = pd.read_csv(dataset_path, encoding="latin1")

        required_cols = [
            "adr",
            "hotel",
            "arrival_date_month",
            "market_segment",
            "lead_time"
        ]

        missing_cols = [
            col for col in required_cols
            if col not in df.columns
        ]

        if missing_cols:
            st.error(
                f"Kolom dataset tidak lengkap: {missing_cols}"
            )

        else:
            df["adr"] = pd.to_numeric(
                df["adr"], errors="coerce"
            )

            df["lead_time"] = pd.to_numeric(
                df["lead_time"], errors="coerce"
            )

            df = df.dropna(
                subset=[
                    "adr",
                    "hotel",
                    "arrival_date_month",
                    "market_segment",
                    "lead_time"
                ]
            )

            # Mengikuti batas ADR pada notebook
            df = df[
                (df["adr"] > 0) &
                (df["adr"] < 1000)
            ].copy()

            if df.empty:
                st.warning("Tidak terdapat data valid.")

            else:

                # RINGKASAN DATA
                st.markdown("### Ringkasan Pasar")

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Rata-rata ADR",
                    f"{df['adr'].mean():,.2f}"
                )

                col2.metric(
                    "Median ADR",
                    f"{df['adr'].median():,.2f}"
                )

                col3.metric(
                    "Jumlah Pemesanan",
                    f"{len(df):,}"
                )

                st.divider()
                
                # ADR BERDASARKAN HOTEL
                col1, col2 = st.columns(2)

                with col1:
                    st.markdown(
                        "**Rata-rata ADR berdasarkan Jenis Hotel**"
                    )

                    adr_hotel = (
                        df.groupby("hotel")["adr"]
                        .mean()
                        .sort_values(ascending=False)
                    )

                    st.bar_chart(
                        adr_hotel,
                        height=260
                    )

                with col2:
                    st.markdown(
                        "**Jumlah Pemesanan berdasarkan Hotel**"
                    )

                    jumlah_hotel = (
                        df["hotel"]
                        .value_counts()
                    )

                    st.bar_chart(
                        jumlah_hotel,
                        height=260
                    )

                # TREN BULANAN
                st.markdown("### Pola Musiman dan Tren Waktu")

                month_order = [
                    "January", "February", "March",
                    "April", "May", "June",
                    "July", "August", "September",
                    "October", "November", "December"
                ]

                df["arrival_date_month"] = pd.Categorical(
                    df["arrival_date_month"],
                    categories=month_order,
                    ordered=True
                )

                col1, col2 = st.columns(2)

                with col1:
                    st.markdown(
                        "**Rata-rata ADR per Bulan Kedatangan**"
                    )

                    adr_bulan = (
                        df.groupby(
                            ["arrival_date_month", "hotel"],
                            observed=False
                        )["adr"]
                        .mean()
                        .unstack()
                    )

                    st.line_chart(
                        adr_bulan,
                        height=260
                    )

                with col2:
                    st.markdown(
                        "**Jumlah Pemesanan per Bulan**"
                    )

                    jumlah_bulan = (
                        df.groupby(
                            "arrival_date_month",
                            observed=False
                        )
                        .size()
                    )

                    st.bar_chart(
                        jumlah_bulan,
                        height=260
                    )

                # MARKET SEGMENT
                st.markdown("### Analisis Segmen Pasar")

                col1, col2 = st.columns(2)

                with col1:
                    st.markdown(
                        "**Rata-rata ADR berdasarkan Market Segment**"
                    )

                    adr_segment = (
                        df.groupby("market_segment")["adr"]
                        .mean()
                        .sort_values(ascending=False)
                    )

                    st.bar_chart(
                        adr_segment,
                        height=260
                    )

                with col2:
                    st.markdown(
                        "**Jumlah Pemesanan berdasarkan Market Segment**"
                    )

                    jumlah_segment = (
                        df["market_segment"]
                        .value_counts()
                    )

                    st.bar_chart(
                        jumlah_segment,
                        height=260
                    )

                # DISTRIBUSI ADR
                st.markdown("### Distribusi Harga Kamar")

                distribusi = pd.cut(
                    df["adr"],
                    bins=10
                ).value_counts(sort=False)

                distribusi.index = distribusi.index.astype(str)

                st.bar_chart(
                    distribusi,
                    height=260
                )

                # LEAD TIME DAN ADR
                st.markdown("### Hubungan Lead Time dengan ADR")

                scatter_data = df[
                    ["lead_time", "adr"]
                ].sample(
                    min(2500, len(df)),
                    random_state=42
                )

                st.scatter_chart(
                    scatter_data,
                    x="lead_time",
                    y="adr",
                    height=280
                )

                # TOP NEGARA
                if "country" in df.columns:

                    st.markdown("### Negara Asal Tamu")

                    top_country = (
                        df["country"]
                        .value_counts()
                        .head(10)
                    )

                    st.bar_chart(
                        top_country,
                        height=260
                    )

                # PEMBATALAN
                if "is_canceled" in df.columns:

                    st.markdown("### Analisis Pembatalan")

                    pembatalan = (
                        df["is_canceled"]
                        .value_counts()
                        .rename({
                            0: "Tidak Batal",
                            1: "Batal"
                        })
                    )

                    st.bar_chart(
                        pembatalan,
                        height=260
                    )

                # RINGKASAN TEMUAN
                st.markdown("### Ringkasan Temuan")

                hotel_tertinggi = adr_hotel.idxmax()
                segment_tertinggi = adr_segment.idxmax()

                st.info(
                    f"Jenis hotel dengan rata-rata ADR tertinggi "
                    f"adalah **{hotel_tertinggi}**."
                )

                st.info(
                    f"Market segment dengan rata-rata ADR tertinggi "
                    f"adalah **{segment_tertinggi}**."
                )

                if not adr_bulan.empty:
                    bulan_tertinggi = (
                        adr_bulan.mean(axis=1).idxmax()
                    )

                    st.info(
                        f"Bulan dengan rata-rata ADR tertinggi "
                        f"adalah **{bulan_tertinggi}**."
                    )

                with st.expander("Lihat Data Dataset"):
                    st.dataframe(
                        df.head(100),
                        use_container_width=True
                    )

    except Exception as e:
        st.error("Dataset gagal diproses.")
        st.code(str(e))

