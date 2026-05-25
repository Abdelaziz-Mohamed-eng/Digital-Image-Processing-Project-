import streamlit as st
import cv2
import numpy as np
import matplotlib.pyplot as plt

st.set_page_config(page_title="Digital Image Processing", layout="wide")
st.title("🖼️ Digital Image Processing Project")

if "original" not in st.session_state:
    st.session_state.original = None 

def load_image(file):
    arr = np.frombuffer(file.read(), np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)

def show(img_bgr):
    if img_bgr is None:
        return None
    if len(img_bgr.shape) == 2:          
        return img_bgr
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


left, right = st.columns(2)


with left:
    st.subheader("📂 Original Image")
    uploaded = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png", "bmp"])
    if uploaded:
        st.session_state.original = load_image(uploaded)

    if st.session_state.original is not None:
        h, w = st.session_state.original.shape[:2]
        st.image(show(st.session_state.original), caption=f"Size: {w} × {h} px", use_container_width=True)
    else:
        st.info("Upload an image to get started.")


with right:
    st.subheader("⚙️ Processed Image")

    if st.session_state.original is None:
        st.info("Upload an image on the left first.")
        st.stop()

    img = st.session_state.original.copy()
    result = img.copy()


    with st.expander("🎨 Color Space Conversion", expanded=False):
        color_space = st.radio("Convert to:", ["RGB (original)", "Grayscale", "HSV"], horizontal=True)
        if color_space == "Grayscale":
            result = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        elif color_space == "HSV":
            result = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        # else:
        #     result = img.copy()


    with st.expander("📊 Channel Extraction", expanded=False):
        ch = st.radio("Extract channel:", ["Original", "Red (R)", "Green (G)", "Blue (B)"], horizontal=True)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if ch == "Red (R)":
            result = rgb[:, :, 0]
        elif ch == "Green (G)":
            result = rgb[:, :, 1]
        elif ch == "Blue (B)":
            result = rgb[:, :, 2]
        # else:
        #     result = img.copy()


    with st.expander("✂️ Crop Image", expanded=False):
        h0, w0 = img.shape[:2]
        st.write(f"Image size: **{w0} × {h0}** px")
        c1, c2 = st.columns(2)
        x1 = c1.number_input("X start", 0, w0-1, 0)
        y1 = c2.number_input("Y start", 0, h0-1, 0)
        x2 = c1.number_input("X end",   1, w0,   w0)
        y2 = c2.number_input("Y end",   1, h0,   h0)
        if st.button("Crop"):
            result = img[int(y1):int(y2), int(x1):int(x2)]



    with st.expander("➕ Arithmetic"):
        arith_op = st.radio("Operation:", ["Original", "Add", "Subtract", "Multiply"])
        scalar   = st.slider("Scalar value", 0, 255, 50)

        if arith_op != "Original":
            gray = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY)
            if arith_op == "Add":
                result = cv2.add(gray, scalar)
            elif arith_op == "Subtract":
                result = cv2.subtract(gray, scalar)
            elif arith_op == "Multiply":
                result = cv2.multiply(gray, scalar )


    with st.expander("🔀 Two-Image Operations (Add / Sub / Mul / OR / XOR / AND)", expanded=False):
        op2 = st.selectbox("Operation:", ["Original", "Add", "Subtract", "Multiply", "OR", "XOR", "AND"])

        if op2 != "Original":
            img2_file = st.file_uploader("Upload second image", type=["jpg", "jpeg", "png", "bmp"], key="img2")

            if img2_file:
                img2 = load_image(img2_file)
                img2 = cv2.resize(img2, (img.shape[1], img.shape[0]))
                gray1 = cv2.cvtColor(img,  cv2.COLOR_BGR2GRAY)
                gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

                if op2 == "Add":
                    result = cv2.add(gray1, gray2)
                elif op2 == "Subtract":
                    result = cv2.subtract(gray1, gray2)
                elif op2 == "Multiply":
                    result = cv2.multiply(gray1, gray2)
                elif op2 == "OR":
                    result = cv2.bitwise_or(gray1, gray2)
                elif op2 == "XOR":
                    result = cv2.bitwise_xor(gray1, gray2)
                elif op2 == "AND":
                    result = cv2.bitwise_and(gray1, gray2)
            else:
                st.info("Upload a second image to apply the operation.")
        # else: 
        #     result = img.copy()



    with st.expander("🔆 Image Enhancement", expanded=False):
        opt = st.radio("Method:", ["Original" , "Gamma Correction", "Histogram Stretching", "Histogram Equalization"], horizontal=True)
        gray_e  = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        if opt != "Original":

            if opt == "Gamma Correction":
                gamma_val = st.slider("Gamma value", 0.1, 3.0, 0.5, 0.1)
                norm   = gray_e / 255.0
                result = np.uint8(np.power(norm, gamma_val) * 255)

            elif opt == "Histogram Stretching":
                low_p  = st.slider("Low  clip value", 0,   254, 0)
                high_p = st.slider("High clip value", 1,   255, 70)
                stretch = 255 * ((gray_e - low_p) / (high_p - low_p))
                stretch[gray_e < low_p]  = 0
                stretch[gray_e > high_p] = 255
                result = np.uint8(stretch)

            elif opt == "Histogram Equalization":
                result = cv2.equalizeHist(gray_e)
        # else:
        #     result = img.copy()

    with st.expander("📈 Histogram Analysis", expanded=False):
        if st.button("Calculate Histogram"):
            if len(result.shape) == 2:
                gray = result
            else:
                gray = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY)
        
            hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
            mean = gray.mean()

            brightness = "🌑 Dark" if mean < 85 else ("🌤️ Medium" if mean < 170 else "☀️ Bright")
            st.metric("Average Brightness", f"{mean:.1f} / 255", brightness)

            plt.plot(hist)
            st.pyplot(plt.gcf())
            plt.close()


    with st.expander("🔵 Linear Filters", expanded=False):
        lin_filter = st.radio("Filter:", ["Original" , "Average", "Gaussian", "Laplacian"], horizontal=True)
        k = st.slider("Kernel size (odd)", 3, 15, 3, 2)

        if lin_filter != "Original":
            if lin_filter == "Average":
                result = cv2.blur(img, (k, k))
            elif lin_filter == "Gaussian":
                result = cv2.GaussianBlur(img, (k, k) , 0)
            elif lin_filter == "Laplacian":
                gray_l = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                result = cv2.convertScaleAbs(cv2.Laplacian(gray_l, cv2.CV_64F))
        # else:
        #     result = img.copy()


    with st.expander("🟠 Non-Linear Filters", expanded=False):
        nl_filter = st.radio("Filter:", ["Original" , "Median", "Min", "Max" , "Opening" , "Closing" , "Internal Boundry" , "External Boundry" , "Morphological gradient"], horizontal=True)
        k2 = st.slider("Kernel size", 3, 15, 3, 2, key="k2")

        if nl_filter != "Original":
            if nl_filter == "Median":
                result = cv2.medianBlur(img, k2)
            elif nl_filter == "Min (Erode)":
                result = cv2.erode(img,None)
            elif nl_filter == "Max (Dilate)":
                result = cv2.dilate(img, None)
            elif nl_filter == "Opening":
                erod = cv2.erode(img , np.ones((k2, k2), np.uint8))
                result = cv2.dilate(erod , np.ones((k2, k2), np.uint8))
            elif nl_filter == "Closing":
                dil = cv2.dilate(img , np.ones((k2, k2), np.uint8))
                result = cv2.erode(dil , np.ones((k2, k2), np.uint8))
            elif nl_filter == "Internal Boundry":
                st.warning("Note: The image must be binary (black and white) before applying this filter.")
                erod = cv2.erode(img , np.ones((k2, k2), np.uint8))
                result = img - erod
            elif nl_filter == "External Boundry":
                st.warning("Note: The image must be binary (black and white) before applying this filter.")
                dil = cv2.dilate(img , np.ones((k2, k2), np.uint8))
                result = dil - img
            elif nl_filter == "Morphological gradient":
                st.warning("Note: The image must be binary (black and white) before applying this filter.")
                erod = cv2.erode(img , np.ones((k2, k2), np.uint8))
                dil = cv2.dilate(img , np.ones((k2, k2), np.uint8))
                result = dil - erod
        # else:
        #     result = img.copy()


    with st.expander("🔴 Edge Detection & Morphology", expanded=False):
        edge_method = st.radio("Method:",[ "Original" , "Sobel", "Prewitt", "Roberts"],horizontal=True)
        gray_ed = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        if edge_method != "Original":
            if edge_method == "Sobel":
                kx = np.array([[-1,-2,-1],[0,0,0],[1,2,1]])
                ky = np.array([[-1,0,1],[-2,0,2],[-1,0,1]])
                fx = cv2.filter2D(gray_ed, cv2.CV_64F, kx)
                fy = cv2.filter2D(gray_ed, cv2.CV_64F, ky)
                result = cv2.convertScaleAbs(cv2.magnitude(fx, fy))

            elif edge_method == "Prewitt":
                kx = np.array([[-1,-1,-1],[0,0,0],[1,1,1]])
                ky = np.array([[-1,0,1],[-1,0,1],[-1,0,1]])
                fx = cv2.filter2D(gray_ed, cv2.CV_64F, kx)
                fy = cv2.filter2D(gray_ed, cv2.CV_64F, ky)
                result = cv2.convertScaleAbs(cv2.magnitude(fx, fy))

            elif edge_method == "Roberts":
                kx = np.array([[0,0,0],[0,-1,0],[0,0,1]])
                ky = np.array([[0,0,0],[0,0,-1],[0,1,0]])
                fx = cv2.filter2D(gray_ed, cv2.CV_64F, kx)
                fy = cv2.filter2D(gray_ed, cv2.CV_64F, ky)
                result = cv2.convertScaleAbs(cv2.magnitude(fx, fy))
        # else:
        #     result = img.copy()


    st.image(show(result), caption="Processed Image", use_container_width=True)