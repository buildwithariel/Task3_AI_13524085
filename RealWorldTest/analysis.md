# Analisis Prediksi RealWorldTest

| character_id | nama | prediksi model | prob (dere/kuu/tsun) | self-assessment |
|---|---|---|---|---|
| arrriiell123319 | Ariel Cornelius Sitorus | **kuudere** | 0.142 / 0.506 / 0.352 | kuudere, **cocok** |
| allddooyy24r | Aldoy STI'23 | deredere | 0.416 / 0.182 / 0.401 | (belum ada ground truth) |

## Ariel, modelnya bener, gw emang kuudere sejati

Model nembak kuudere dengan margin lumayan jelas (0.506, ngalahin tsundere 0.352 dan deredere yang cuma 0.142), dan ini emang cocok sama gw yang sebenarnya, baik di dunia ini maupun isekai.

Kenapa bisa nebak segitu:
- **Teks personality**-nya emang lebih ke nada tenang-analitis: kalem, fokus ke hal teknis ("ngulik sesuatu sampai ngerti dalemnya", AI/ML, robotics, computer vision), nawarin bantuan juga santai bukan heboh. Pas banget sama ciri kuudere: kalem di luar tapi peduli kalau digali, bukan ekspresif meledak-ledak (deredere) atau panas-dingin kontradiktif (tsundere).
- **Foto**-nya kemungkinan ekspresi netral/kalem (ya namanya juga foto profil biasa), beda jauh sama gambar anime training data yang ekspresinya biasanya dilebih-lebihin per archetype. Foto netral ini kemungkinan nguatin sinyal ke kuudere lewat image encoder.
- Tapi confidence-nya cuma ~0.5 (bukan >0.8), jadi model juga nangkep ada elemen "ramai"/antusias di teks (banyak ajakan ngobrol, emoji) yang narik dikit ke deredere/tsundere, makanya nggak menang telak-telak amat.

## Aldoy, belum bisa dinilai

Prediksinya deredere, tapi marginnya tipis banget (0.416 vs tsundere 0.401, beda 0.015 doang, nyaris koin lempar). Belum ada info archetype yang Aldoy sendiri anggap cocok, jadi belum bisa bilang model ini bener atau salah buat dia. Yang pasti ini kasus low-confidence, jangan terlalu percaya prediksinya karena hampir seri sama tsundere.

## Kalau model salah, biasanya karena ini

Walau buat gw modelnya tepat, ada beberapa hal yang bikin prediksi ke foto asli (bukan karakter anime) rawan meleset:
- **Domain gap**: modelnya dilatih di gambar anime bergaya ilustrasi, sedangkan `RealWorldTest` pakai foto asli manusia, fitur visualnya (garis, ekspresi, warna) beda jauh dari training distribution.
- **Personality text-nya bukan narasi karakter fiksi** yang biasanya sengaja nonjolin satu trait dominan, tapi bio medsos yang isinya campur aduk topik, jadi sinyal archetype-nya lebih berisik/noisy.
- **3 kelas ini emang suka tumpang tindih**, orang bisa punya sisi kalem sekaligus sisi ramai, jadi kalau probabilitas top-1 dan top-2 mepet (kayak kasus Aldoy), gampang salah tebak walau modelnya sendiri nggak "rusak".
