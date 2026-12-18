# SPDX-License-Identifier: AGPL-3.0-only
from pathlib import Path
import sys
base=Path(sys.argv[1])
s=(base/'integer_queue.inc').read_text()
assert 'size_t(cols)*32*groups' in s
s=s.replace("check(vkCreateInstance", """VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.apiVersion=VK_API_VERSION_1_3;
        ci.pApplicationInfo=&app;
        check(vkCreateInstance""").replace("check(vkCreateDevice", """VkPhysicalDeviceShaderIntegerDotProductFeatures dot{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES};
        VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        features.pNext=&dot;
        vkGetPhysicalDeviceFeatures2(gpu,&features);
        require(dot.shaderIntegerDotProduct,"packed integer dot");
        dc.pNext=&dot;
        check(vkCreateDevice""")
Path('queue.inc').write_text(s.replace('size_t(cols)*32*groups','size_t(cols)*272*groups').replace('size_t(rows)*32*groups','size_t(rows)*256*groups'))
s=(base/'one_planes.py').read_text()
assert '4,2304,1152' in s and '.K=2304,.N=1152' in s
Path('planes.py').write_text(s.replace('4,2304,1152','4,3072,384').replace('.K=2304,.N=1152','.K=3072,.N=384').replace('72 x 4 x 1152','96 x 4 x 384'))
