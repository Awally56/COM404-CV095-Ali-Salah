# Classroom Photo Sources & Consent Instructions

## Current Interim Sample Photos (Wikimedia Commons)

Because no personal consented classroom photographs were present in the workspace initially,
these 10 open-license classroom photographs from Wikimedia Commons are included as verifiable,
reproducible test samples with manually verified ground-truth visible face counts.

| File | True Faces | Wikimedia Commons Title | License | URL |
|---|---:|---|---|---|
| `classroom_01.jpg` | 4 | File:A classroom of Afghan students share a laugh during a visit from Afghan National Civil Order Police and Coalition Forces. (4677626513).jpg | Public domain | https://commons.wikimedia.org/wiki/File:A_classroom_of_Afghan_students_share_a_laugh_during_a_visit_from_Afghan_National_Civil_Order_Police_and_Coalition_Forces._(4677626513).jpg |
| `classroom_02.jpg` | 4 | File:Soldier Shares Perspectives With High School Students (7744934).jpg | Public domain | https://commons.wikimedia.org/wiki/File:Soldier_Shares_Perspectives_With_High_School_Students_(7744934).jpg |
| `classroom_03.jpg` | 5 | File:Students at Baozhong Junior High School 20121130.jpg | CC BY 2.0 | https://commons.wikimedia.org/wiki/File:Students_at_Baozhong_Junior_High_School_20121130.jpg |
| `classroom_04.jpg` | 6 | File:Professor and students in a university classroom in Tennessee.jpg | CC BY 4.0 | https://commons.wikimedia.org/wiki/File:Professor_and_students_in_a_university_classroom_in_Tennessee.jpg |
| `classroom_05.jpg` | 9 | File:Test (student assessment).jpeg | Public domain | https://commons.wikimedia.org/wiki/File:Test_(student_assessment).jpeg |
| `classroom_06.jpg` | 9 | File:Biology Classroom Christ School.jpg | CC BY-SA 4.0 | https://commons.wikimedia.org/wiki/File:Biology_Classroom_Christ_School.jpg |
| `classroom_07.jpg` | 11 | File:Defense.gov photo essay 091118-D-7203C-005.jpg | Public domain | https://commons.wikimedia.org/wiki/File:Defense.gov_photo_essay_091118-D-7203C-005.jpg |
| `classroom_08.jpg` | 16 | File:Student in Class, Tulane University, September 2002.jpg | CC BY 2.0 | https://commons.wikimedia.org/wiki/File:Student_in_Class,_Tulane_University,_September_2002.jpg |
| `classroom_09.jpg` | 16 | File:Calhan High School Senior Classroom by David Shankbone.jpg | CC BY-SA 3.0 | https://commons.wikimedia.org/wiki/File:Calhan_High_School_Senior_Classroom_by_David_Shankbone.jpg |
| `classroom_10.jpg` | 22 | File:A classroom with students at the College of Medicine, FUASK.jpg | CC BY-SA 4.0 | https://commons.wikimedia.org/wiki/File:A_classroom_with_students_at_the_College_of_Medicine,_FUASK.jpg |

## How to Replace with Your Own Consented Classroom Photos

1. Delete or move the sample `.jpg` files out of `data/classroom/photos/`.
2. Copy your own consented classroom photos (`.jpg` or `.png`) into `data/classroom/photos/`.
3. Update `data/classroom/labels.csv` (either manually or by running `python -m src.label_classroom --relabel-all`), setting `consent_status` to `consented` and `source` to `self-collected`.
4. Run `python main.py` to automatically re-evaluate all detectors, regenerate all figures and tables, and rebuild `report/CV095_Report.pdf`.
