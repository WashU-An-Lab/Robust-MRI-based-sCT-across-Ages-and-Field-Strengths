要修改的地方：
ptraining.sh：
dir_image——训练集path
dir_model——模型存储path

train.py:
line 151-153——"*_mri.nii.gz"换成你的mri文件名格式，"*_mask.nii.gz"换成你的head mask文件名格式，"*_ct.nii.gz"换成你的ct文件名格式

ppredicting.sh：
model_path——模型存储path
image_path——test/val集path
output_path——结果存储path（path最后一个字符没有“/”）
--start --end --inter——代表开始和结束的iteration，inter代表每隔多少个iteration生成一次evaluation结果（左闭右开），要和ptraining.sh里的“--save_model_every”保持一致

predicting.py:
和train一样修改文件名格式




train model：
1) cd到项目目录
2) chmod +x ptraining.sh    (第一次运行时需要执行)
3) ./ptraining.sh 0   (最后的数字代表gpu index)
4）如果要load模型继续train，添加“--pretrained_model xxxx”，xxxx为起始的iteration，例如1000

test/validation：
1) cd到项目目录
2) chmod +x ppredicting.sh      (第一次运行时需要执行)
3) ./ppredicting.sh 0   (最后的数字代表gpu index)


建议跑到6000时开始做evaluation，一般来说跑到10000就可以结束然后根据validation取最好的结果做testing