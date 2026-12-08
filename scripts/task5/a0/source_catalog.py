"""Attach public acquisition and version information to the verified geometric inventory."""
import csv,sys
from pathlib import Path
p=Path(sys.argv[1])
def origin(n):
    if n.startswith('Sch'):return 'ThomasYeoLab/CBIG','634f676630929a71297852d01dd92a287103e861, 7 Networks','Nilearn / CBIG','https://github.com/ThomasYeoLab/CBIG'
    if n.startswith('Tian'):return 'Tian subcortex','dcad93421ea8021d6c5738df0a915a2223cd82aa, 3T','官方仓库','https://github.com/yetianmed/subcortex'
    if n.startswith('Yeo'):return 'Yeo 2011 / Neuroparc','MNI152NLin6 strict, SHA-256 对齐台账','Nilearn / Neuroparc','https://github.com/neurodata/neuroparc'
    if n.startswith('Choi'):return 'Choi 2012 / FreeSurfer','conformed MNI152 1 mm TightMask；原始 SHA 对齐台账','FreeSurfer 官方 annex','https://freesurfer.net/fswiki/StriatumParcellation_Choi2012'
    if n.startswith(('Buck','SUIT','MDTB')):return 'Diedrichsen Lab cerebellar atlases','6857dfa732de6dd60c94da2f84d0b15ccf316618，MNI 空间发布版','官方仓库','https://github.com/DiedrichsenLab/cerebellar_atlases'
    if n.startswith('HO'):return 'FSL Harvard–Oxford','maxprob-thr25-2mm；皮层下剔除皮层、脑室、白质，脑干独立','Nilearn / FSL','https://fsl.fmrib.ox.ac.uk/fsl/docs/other/datasets.html'
    if n.startswith('Gordon'):return 'Gordon / NeuroDOT','0b9fdde17503f3cba7622ec575a914dd778edf48，Parcels_MNI_111','项目核验的发布镜像','https://github.com/WUSTL-ORL/NeuroDOT'
    if n.startswith('Glasser'):return 'HCP MMP1.0 体积映射','登记 MMP_in_MNI_corr，非原生表面','项目登记的体积文件','https://github.com/Wenhow1/fc-foundation/blob/main/reports/multiscale_views/reference_sha256.txt'
    if n=='CABcb':return 'Cole–Anticevic','wSubcorGSR 网络标签，仅 CIFTI 两侧小脑体素；原始 12 个槽','官方仓库','https://github.com/ColeLab/ColeAnticevicNetPartition'
    if n=='BN246':return 'Brainnetome atlas','2 mm；MD5 bf977f4c190e298b85b950101b1fe3be 对齐 DataLad 文件指针','官方发布 / OSF 镜像','https://osf.io/download/tq4y7/'
    if n.startswith('DiFuMo'):return 'DiFuMo / TemplateFlow','64 维，MNI152NLin6Asym；原非零及分量峰值 1% / 5%','Nilearn / TemplateFlow','https://github.com/templateflow/tpl-MNI152NLin6Asym'
    if n.startswith('MIST'):return 'Urchs et al. MIST','Figshare 5633638 v1','作者发布','https://doi.org/10.6084/m9.figshare.5633638.v1'
    if n.startswith('BASC'):return 'Cambridge BASC','asym, Figshare file 1861820','Nilearn / 作者发布','https://doi.org/10.6084/m9.figshare.1285615'
    if n=='AAL3':return 'GIN AAL3','AAL3v2 for SPM12 包内的 AAL3v1.nii.gz','Nilearn / GIN','https://www.gin.cnrs.fr/en/tools/aal/'
    if n=='AAL116':return 'AAL','学校登记 aal.nii.gz 的精确版本','项目已登记原件；Nilearn 可取 AAL 系列','https://www.gin.cnrs.fr/en/tools/aal/'
    if n=='CC200':return 'Craddock 200','项目登记体积 CC200.nii.gz','项目登记版本 / Nilearn 同系列','https://preprocessed-connectomes-project.org/abide/Pipelines.html'
    if n=='Shen268':return 'Shen 268','项目登记体积 shen268.nii.gz','项目登记版本 / 作者发布','https://www.nitrc.org/frs/?group_id=51'
    raise ValueError(n)
with (p/'inventory.csv').open() as f:rows=list(csv.DictReader(f))
for r in rows:
    *v,=origin(r['name'])
    r.update(zip(['source','version','access','url'],v))
with (p/'sources.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
