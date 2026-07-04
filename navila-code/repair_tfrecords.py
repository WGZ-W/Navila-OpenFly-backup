#!/usr/bin/env python3
import os
import tensorflow as tf

def repair_with_skip_errors(corrupted_files):
    """尝试修复损坏文件（跳过错误记录）"""
    for filepath in corrupted_files:
        try:
            output_file = filepath.replace('.tfrecord', '_repaired.tfrecord')
            print(f"修复: {os.path.basename(filepath)} -> {os.path.basename(output_file)}")

            # 使用ignore_errors跳过损坏记录
            dataset = tf.data.TFRecordDataset(filepath)
            dataset = dataset.apply(tf.data.experimental.ignore_errors())

            writer = tf.io.TFRecordWriter(output_file)
            recovered = 0

            for record in dataset:
                writer.write(record.numpy())
                recovered += 1

            writer.close()
            print(f"  成功恢复 {recovered} 条记录")

        except Exception as e:
            print(f"  修复失败: {e}")

# 要修复的文件列表
corrupted_files = [
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00487-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00488-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00489-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00490-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00491-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00492-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00493-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00494-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00495-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00496-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00497-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00498-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00499-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00500-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00501-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00502-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00503-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00504-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00505-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00506-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00507-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00508-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00509-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00510-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00511-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00512-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00513-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00514-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00515-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00516-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00517-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00518-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00519-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00520-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00521-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00522-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00523-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00524-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00525-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00526-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00527-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00529-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00530-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00531-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00533-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00534-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00535-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00536-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00537-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00541-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00542-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00544-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00546-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00547-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00548-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00550-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00551-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00552-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00553-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00554-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00556-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00558-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00560-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00561-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00562-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00563-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00564-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00565-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00566-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00567-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00568-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00569-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00572-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00573-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00577-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00579-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00580-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00583-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00584-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00585-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00587-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00589-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00590-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00591-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00593-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00595-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00596-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00597-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00599-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00600-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00601-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00602-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00603-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00604-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00606-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00607-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00609-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00610-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00611-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00612-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00616-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00617-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00620-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00621-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00622-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00625-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00626-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00629-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00630-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00637-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00641-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00642-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00643-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00645-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00648-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00653-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00661-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00663-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00667-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00672-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00674-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00677-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00679-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00683-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00685-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00686-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00694-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00700-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00702-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00703-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00706-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00716-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00717-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00736-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00740-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00746-of-01024',
    '/mnt/sdc/weiguanzhao/OpenFly-rlds-my/vln_history/1.0.0/vln_history-train.tfrecord-00788-of-01024',
]

if __name__ == '__main__':
    repair_with_skip_errors(corrupted_files)
