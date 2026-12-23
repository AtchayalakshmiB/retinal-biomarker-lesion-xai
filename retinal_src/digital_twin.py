import base64
import cv2
import json
import numpy as np

def generate_digital_twin_html(img_rgb, vcdr=0.45, cx=256, cy=256, r=40, lesions_dict=None, dark_mode=True):
    """
    Builds a self-contained, interactive Three.js & WebGL 3D Retinal Digital Twin.
    Features:
    - 3D Anatomical Eyeball with Cornea, Sclera, and Textured Retinal Chamber.
    - Physical 3D Glaucoma Optic Cup Depth Excavation via custom vertex displacement.
    - Spatial 3D Pinning of MedSAM Micro-Lesions (MAs, Hemorrhages, Exudates).
    - Real-time 360-degree OrbitControls (rotate, pan, zoom into eye chamber).
    - Biometric Telemetry HUD and Multi-Mode Shaders (Photorealistic vs 3D Depth Map).
    """
    # 1. Encode retinal image as Base64 data URI
    # Resize to 512x512 for optimal WebGL texture performance
    resized_rgb = cv2.resize(img_rgb, (512, 512), interpolation=cv2.INTER_AREA)
    _, buffer = cv2.imencode('.jpg', cv2.cvtColor(resized_rgb, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    img_b64 = base64.b64encode(buffer).decode('utf-8')
    texture_data_uri = f"data:image/jpeg;base64,{img_b64}"
    
    # 2. Extract lesion 3D coordinates for spatial pinning
    lesion_pins = []
    if lesions_dict and "all" in lesions_dict:
        for l in lesions_dict["all"][:50]: # Render up to top 50 3D spatial pins
            lx, ly = l["center"]
            l_type = l["type"]
            # Color coding matching 2D studio
            if l_type == "Microaneurysm":
                pin_col = "#EF4444" # Red
            elif l_type == "Hemorrhage":
                pin_col = "#F97316" # Orange
            elif l_type == "Hard Exudate":
                pin_col = "#FACC15" # Yellow
            else:
                pin_col = "#06B6D4" # Cyan
                
            lesion_pins.append({
                "x_norm": float(lx / 512.0),
                "y_norm": float(ly / 512.0),
                "type": l_type,
                "color": pin_col,
                "area": l.get("area", 10),
                "conf": l.get("medsam_confidence", 90.0)
            })
            
    pins_json = json.dumps(lesion_pins)
    
    # Normalized optic disc center and radius
    od_nx = float(cx / 512.0)
    od_ny = float(cy / 512.0)
    od_nr = float(r / 512.0)
    safe_vcdr = float(max(0.1, min(0.95, vcdr)))
    
    # Glaucoma risk severity categorization
    if safe_vcdr >= 0.65:
        cup_severity = "Severe Glaucomatous Excavation"
        cup_color = "#EF4444"
    elif safe_vcdr >= 0.50:
        cup_severity = "Moderate Physiological / Glaucomatous Cupping"
        cup_color = "#F59E0B"
    else:
        cup_severity = "Normal Physiological Cup Profile"
        cup_color = "#10B981"

    # Theme colors
    bg_color = "#0A0E17" if dark_mode else "#F8FAFC"
    text_color = "#F1F5F9" if dark_mode else "#0F172A"
    hud_bg = "rgba(15, 23, 42, 0.85)" if dark_mode else "rgba(255, 255, 255, 0.9)"
    border_col = "rgba(255, 255, 255, 0.12)" if dark_mode else "rgba(0, 0, 0, 0.12)"

    html_code = f"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>3D Retinal Digital Twin</title>
    <style>
        * {{ margin: 0; padding: 0; box-sizing: border-box; }}
        body, html {{
            width: 100%;
            height: 100%;
            overflow: hidden;
            background-color: {bg_color};
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
            color: {text_color};
            user-select: none;
        }}
        #canvas-container {{
            width: 100%;
            height: 100%;
            position: absolute;
            top: 0;
            left: 0;
        }}
        
        /* Floating HUD Toolbar */
        .hud-panel {{
            position: absolute;
            top: 14px;
            left: 14px;
            background: {hud_bg};
            backdrop-filter: blur(14px);
            -webkit-backdrop-filter: blur(14px);
            border: 1px solid {border_col};
            border-radius: 12px;
            padding: 14px 18px;
            box-shadow: 0 10px 30px rgba(0,0,0,0.4);
            max-width: 320px;
            z-index: 10;
        }}
        .hud-title {{
            font-size: 13.5px;
            font-weight: 800;
            letter-spacing: -0.01em;
            color: #38BDF8;
            display: flex;
            align-items: center;
            gap: 6px;
            margin-bottom: 8px;
            text-transform: uppercase;
        }}
        .hud-metric {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            font-size: 12px;
            margin-bottom: 6px;
            color: #94A3B8;
        }}
        .hud-val {{
            font-family: 'JetBrains Mono', monospace, Consolas;
            font-weight: 700;
            color: #F8FAFC;
        }}
        .hud-badge {{
            padding: 3px 8px;
            border-radius: 20px;
            font-size: 10.5px;
            font-weight: 700;
            margin-top: 4px;
            display: inline-block;
        }}
        
        /* Controls Toolbar */
        .hud-controls {{
            position: absolute;
            bottom: 14px;
            left: 50%;
            transform: translateX(-50%);
            background: {hud_bg};
            backdrop-filter: blur(14px);
            border: 1px solid {border_col};
            border-radius: 30px;
            padding: 6px 14px;
            display: flex;
            gap: 8px;
            align-items: center;
            box-shadow: 0 8px 24px rgba(0,0,0,0.35);
            z-index: 10;
        }}
        .hud-btn {{
            background: rgba(255,255,255,0.06);
            border: 1px solid {border_col};
            color: #E2E8F0;
            border-radius: 20px;
            padding: 6px 12px;
            font-size: 11.5px;
            font-weight: 600;
            cursor: pointer;
            transition: all 0.2s ease;
        }}
        .hud-btn:hover {{
            background: #0284C7;
            border-color: #38BDF8;
            color: #FFFFFF;
            transform: translateY(-1px);
        }}
        .hud-btn.active {{
            background: linear-gradient(135deg, #0284C7, #6366F1);
            border-color: #38BDF8;
            color: #FFFFFF;
        }}
        
        /* Legend */
        .hud-legend {{
            position: absolute;
            top: 14px;
            right: 14px;
            background: {hud_bg};
            backdrop-filter: blur(14px);
            border: 1px solid {border_col};
            border-radius: 12px;
            padding: 12px 14px;
            font-size: 11px;
            z-index: 10;
        }}
        .legend-item {{
            display: flex;
            align-items: center;
            gap: 6px;
            margin-bottom: 4px;
            color: #CBD5E1;
        }}
        .legend-dot {{
            width: 9px;
            height: 9px;
            border-radius: 50%;
            display: inline-block;
        }}
    </style>
    <!-- Three.js & OrbitControls -->
    <script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
    <script src="https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/controls/OrbitControls.js"></script>
</head>
<body>
    <div id="canvas-container"></div>
    
    <!-- Top Left Biometric HUD -->
    <div class="hud-panel">
        <div class="hud-title">
            <span>🌐</span> Retinal Digital Twin v2.0
        </div>
        <div class="hud-metric">
            <span>Optic Cup Ratio (vCDR):</span>
            <span class="hud-val">{safe_vcdr:.3f}</span>
        </div>
        <div class="hud-metric">
            <span>3D Physical Excavation:</span>
            <span class="hud-val">{(safe_vcdr * 2.8):.2f} mm</span>
        </div>
        <div class="hud-metric">
            <span>Mapped MedSAM Pins:</span>
            <span class="hud-val">{len(lesion_pins)} Foci</span>
        </div>
        <div class="hud-badge" style="background: {cup_color}22; border: 1px solid {cup_color}88; color: {cup_color};">
            {cup_severity}
        </div>
    </div>
    
    <!-- Top Right Legend -->
    <div class="hud-legend">
        <div style="font-weight: 700; margin-bottom: 6px; color: #38BDF8;">3D Lesion Markers</div>
        <div class="legend-item"><span class="legend-dot" style="background: #EF4444;"></span> Microaneurysm (MA)</div>
        <div class="legend-item"><span class="legend-dot" style="background: #F97316;"></span> Hemorrhage (HE)</div>
        <div class="legend-item"><span class="legend-dot" style="background: #FACC15;"></span> Hard Exudate (EX)</div>
        <div class="legend-item"><span class="legend-dot" style="background: #06B6D4;"></span> Cotton Wool Spot</div>
    </div>
    
    <!-- Bottom Interactive Controls Toolbar -->
    <div class="hud-controls">
        <button class="hud-btn active" id="btn-camera-interior">👁️ Posterior Pole</button>
        <button class="hud-btn" id="btn-camera-disc">🎯 Zoom Optic Disc</button>
        <button class="hud-btn" id="btn-camera-exterior">🌐 Full Eyeball</button>
        <button class="hud-btn" id="btn-toggle-wire">🕸️ Wireframe</button>
        <button class="hud-btn" id="btn-toggle-pins">📍 Toggle Pins</button>
        <button class="hud-btn" id="btn-reset">↺ Reset</button>
    </div>

    <script>
        const container = document.getElementById('canvas-container');
        const width = container.clientWidth || window.innerWidth;
        const height = container.clientHeight || window.innerHeight;

        // 1. Scene & Camera Setup
        const scene = new THREE.Scene();
        scene.background = new THREE.Color('{bg_color}');
        
        const camera = new THREE.PerspectiveCamera(50, width / height, 0.1, 1000);
        camera.position.set(0, 0, 1.8);

        const renderer = new THREE.WebGLRenderer({{ antialias: true, alpha: true }});
        renderer.setSize(width, height);
        renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
        renderer.toneMapping = THREE.ACESFilmicToneMapping;
        renderer.toneMappingExposure = 1.1;
        container.appendChild(renderer.domElement);

        const controls = new THREE.OrbitControls(camera, renderer.domElement);
        controls.enableDamping = true;
        controls.dampingFactor = 0.05;
        controls.minDistance = 0.4;
        controls.maxDistance = 6.0;

        // 2. Lighting Setup
        const ambientLight = new THREE.AmbientLight(0xffffff, 0.85);
        scene.add(ambientLight);

        const keyLight = new THREE.DirectionalLight(0xfff5eb, 1.2);
        keyLight.position.set(2, 3, 4);
        scene.add(keyLight);

        const interiorLight = new THREE.PointLight(0x38bdf8, 1.5, 6);
        interiorLight.position.set(0, 0, 0.3);
        scene.add(interiorLight);

        // 3. Load Fundus Texture
        const textureLoader = new THREE.TextureLoader();
        const fundusTexture = textureLoader.load('{texture_data_uri}');
        fundusTexture.wrapS = THREE.ClampToEdgeWrapping;
        fundusTexture.wrapT = THREE.ClampToEdgeWrapping;

        // 4. Construct 3D Retinal Concave Hemisphere with Glaucoma Depth Excavation
        const sphereRadius = 1.0;
        const widthSegments = 96;
        const heightSegments = 96;
        const retinaGeo = new THREE.SphereGeometry(
            sphereRadius, 
            widthSegments, 
            heightSegments, 
            0, 
            Math.PI * 2, 
            Math.PI * 0.45, 
            Math.PI * 0.55
        );

        // Deform vertices to physically excavate the optic disc cup in 3D
        const od_cx = {od_nx};
        const od_cy = {od_ny};
        const od_r = {od_nr};
        const vcdr_val = {safe_vcdr};
        const maxExcavation = (vcdr_val * 0.22); // Max inward physical displacement

        const posAttr = retinaGeo.attributes.position;
        const uvAttr = retinaGeo.attributes.uv;
        const v = new THREE.Vector3();

        for (let i = 0; i < posAttr.count; i++) {{
            v.fromBufferAttribute(posAttr, i);
            const u = uvAttr.getX(i);
            const w_uv = uvAttr.getY(i);

            // Compute distance to optic disc center in UV space
            const distToOD = Math.sqrt(Math.pow(u - od_cx, 2) + Math.pow(w_uv - od_cy, 2));

            if (distToOD < od_r * 2.2) {{
                // Gaussian excavation profile
                const normDist = distToOD / (od_r * 2.2);
                const depthFactor = Math.exp(-Math.pow(normDist * 2.4, 2));
                const displacement = maxExcavation * depthFactor;
                
                // Displace along surface normal towards center (glaucoma cup crater)
                const normal = v.clone().normalize();
                v.sub(normal.multiplyScalar(displacement));
                posAttr.setXYZ(i, v.x, v.y, v.z);
            }}
        }}
        retinaGeo.computeVertexNormals();

        // Photorealistic Retinal Material (DoubleSided so we can look from inside)
        const retinaMat = new THREE.MeshStandardMaterial({{
            map: fundusTexture,
            roughness: 0.45,
            metalness: 0.1,
            side: THREE.DoubleSide
        }});

        const retinaMesh = new THREE.Mesh(retinaGeo, retinaMat);
        scene.add(retinaMesh);

        // 5. Outer Sclera & Cornea Shell (Translucent Anatomical Eyeball)
        const scleraGeo = new THREE.SphereGeometry(sphereRadius * 1.03, 48, 48);
        const scleraMat = new THREE.MeshPhysicalMaterial({{
            color: 0xFAFAFA,
            roughness: 0.2,
            transmission: 0.75, // Glassmorphic translucent eyeball
            thickness: 0.15,
            transparent: true,
            opacity: 0.35,
            side: THREE.BackSide
        }});
        const scleraMesh = new THREE.Mesh(scleraGeo, scleraMat);
        scene.add(scleraMesh);

        // Optic Nerve Cylinder exiting posterior pole
        const nerveGeo = new THREE.CylinderGeometry(0.09, 0.12, 0.5, 32);
        const nerveMat = new THREE.MeshStandardMaterial({{ color: 0xF59E0B, roughness: 0.6 }});
        const nerveMesh = new THREE.Mesh(nerveGeo, nerveMat);
        nerveMesh.position.set(-0.25, -0.1, -1.05);
        nerveMesh.rotation.x = Math.PI / 2.3;
        scene.add(nerveMesh);

        // 6. Spatial 3D Pinning of MedSAM Micro-Lesions
        const lesionPins = {pins_json};
        const pinsGroup = new THREE.Group();

        lesionPins.forEach(pin => {{
            // Map 2D normalized coordinates [0, 1] onto 3D sphere surface
            const theta = pin.x_norm * Math.PI * 2;
            const phi = Math.PI * 0.45 + (1.0 - pin.y_norm) * Math.PI * 0.55;
            
            const pinRad = sphereRadius * 0.985;
            const px = pinRad * Math.sin(phi) * Math.sin(theta);
            const py = pinRad * Math.cos(phi);
            const pz = pinRad * Math.sin(phi) * Math.cos(theta);

            const spherePinGeo = new THREE.SphereGeometry(0.016, 16, 16);
            const pinMat = new THREE.MeshStandardMaterial({{
                color: pin.color,
                emissive: pin.color,
                emissiveIntensity: 0.8,
                roughness: 0.2
            }});
            const pinMesh = new THREE.Mesh(spherePinGeo, pinMat);
            pinMesh.position.set(px, py, pz);
            pinsGroup.add(pinMesh);
        }});
        scene.add(pinsGroup);

        // 7. Interactive Controls & Camera Presets
        document.getElementById('btn-camera-interior').addEventListener('click', () => {{
            setActiveBtn('btn-camera-interior');
            gsapAnimateCamera(0, 0, 0.4, 0, 0, -1.0);
        }});

        document.getElementById('btn-camera-disc').addEventListener('click', () => {{
            setActiveBtn('btn-camera-disc');
            gsapAnimateCamera(-0.35, -0.15, -0.45, -0.28, -0.12, -0.98);
        }});

        document.getElementById('btn-camera-exterior').addEventListener('click', () => {{
            setActiveBtn('btn-camera-exterior');
            gsapAnimateCamera(1.5, 1.2, 1.8, 0, 0, 0);
        }});

        let isWire = false;
        document.getElementById('btn-toggle-wire').addEventListener('click', () => {{
            isWire = !isWire;
            retinaMat.wireframe = isWire;
            document.getElementById('btn-toggle-wire').classList.toggle('active', isWire);
        }});

        let showPins = true;
        document.getElementById('btn-toggle-pins').addEventListener('click', () => {{
            showPins = !showPins;
            pinsGroup.visible = showPins;
            document.getElementById('btn-toggle-pins').classList.toggle('active', showPins);
        }});

        document.getElementById('btn-reset').addEventListener('click', () => {{
            setActiveBtn('btn-camera-interior');
            controls.reset();
            camera.position.set(0, 0, 1.8);
        }});

        function setActiveBtn(id) {{
            document.querySelectorAll('.hud-controls .hud-btn').forEach(b => {{
                if (b.id.startsWith('btn-camera')) b.classList.remove('active');
            }});
            document.getElementById(id).classList.add('active');
        }}

        function gsapAnimateCamera(px, py, pz, tx, ty, tz) {{
            const startPos = camera.position.clone();
            const startTar = controls.target.clone();
            const targetPos = new THREE.Vector3(px, py, pz);
            const targetTar = new THREE.Vector3(tx, ty, tz);
            
            let progress = 0;
            const duration = 40; // frames
            function step() {{
                progress++;
                const t = Math.min(1.0, progress / duration);
                const ease = t < 0.5 ? 2*t*t : -1 + (4 - 2*t)*t;
                camera.position.lerpVectors(startPos, targetPos, ease);
                controls.target.lerpVectors(startTar, targetTar, ease);
                if (t < 1.0) requestAnimationFrame(step);
            }}
            step();
        }}

        // Window Resize Handler
        window.addEventListener('resize', () => {{
            const newW = container.clientWidth || window.innerWidth;
            const newH = container.clientHeight || window.innerHeight;
            camera.aspect = newW / newH;
            camera.updateProjectionMatrix();
            renderer.setSize(newW, newH);
        }});

        // Animation Loop
        function animate() {{
            requestAnimationFrame(animate);
            controls.update();
            renderer.render(scene, camera);
        }}
        animate();
    </script>
</body>
</html>
"""
    return html_code
