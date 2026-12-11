import sys
sys.path.insert(0, 'XXXX-27/XXXX-5/skin_init_2')
import diagnose_augs as D
P = '/XXXX-31/XXXX-11/XXXX-5/comparison_midl/try4lpips_lam_augmented_20pct'
D.ARMS['_lam'] = (P + '/try4lpips_lam_augmented_list.csv', P)
D.main()
